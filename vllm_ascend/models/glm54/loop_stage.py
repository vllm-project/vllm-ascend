# SPDX-License-Identifier: Apache-2.0

"""Running a GLM-5.4 loop stage one step ahead of the engine's calls.

The engine issues every step to every stage as calls on a queue, in order: the
step's ``execute_model``, then its ``sample_tokens``. It keeps issuing steps
while earlier ones are still running, so a stage's queue usually holds the next
step by the time the stage starts the current one.

A stage that shares the loop takes the next step's ``execute_model`` off the
queue as soon as the engine has issued it and runs that microbatch's first trip
at once, before finishing the current microbatch's second trip. The stage after
it does the same, so while the last loop stage runs one microbatch's second trip,
the first loop stage is on the next microbatch's first trip. Every stage still
hands on the step's own microbatch inside the step's own turn, which is what
keeps the engine's pairing of a step with its sampling intact.

The first loop stage decides whether the next step is there, since only it can
look without waiting; it tells the others, because they must take the same calls
off their queues for the hand-offs between the stages to line up.

Nothing the first loop stage sends waits for the last one, and the last one
never sends it anything on the same link: a stage that waited for the stage
after it would idle through that stage's second trip, and the two would take
turns instead of overlapping. Per turn the first stage posts its notice, the
next microbatch's first trip, and, once its own second trip is done, the
current microbatch's second trip; the stage after it takes them in that order.
The messages of a link are paired by the position of the calls on each side,
not by what they hold, so both stages make the same calls in the same order.
The loop's gate goes the other way as a bare tensor on the side: the last
stage sends it when it folds a microbatch's first trip, the first stage asks
for it then and waits for it only where its second trip needs it.

Upstream keeps a ring of sampled tokens on every stage but the last: each
step takes one place in it and, in its sampling call, reserves one for the
tokens that step will have sampled. A loop stage runs two forwards inside one
step, so only the first forward of the turn takes a place, whichever trip it
is; the worker keeps the later forwards of the turn out of the ring. The place
taken is the next step's, since that is the step the first forward runs: it
needs the tokens sampled ``pp_size - 1`` steps before, where any other stage
waits ``pp_size`` steps, so the worker makes a loop stage's ring one place
shorter when it starts.

The loop may be on more than two stages. The first trip still goes from each
stage to the next on the loop's own channel, and the second trip by the
engine's hand-offs: the first stage starts it from the gate, every stage after
it goes on with what the stage before ran, and the last stage folds it. Only
the first stage is sent the gate.
"""

from vllm.logger import logger


def call_of(request):
    """The engine's call ``request``, as taken off a worker's queue, as ``(method, arguments)``.

    vLLM's worker wrapper queues each call as ``(call_id, method, args, kwargs, output_rank)``
    (see ``_execute_worker_rpc`` in its multiprocess executor); a stand-in for the wrapper's
    queue writes the same.
    """
    _call_id, method, args = request[:3]
    return method, args


def loop_model(model):
    """The module that keeps a GLM-5.4 loop pipeline inside the runner's model, or ``None``.

    The runner's model is the registered model (``Glm54ForCausalLM``); the loop
    pipeline is an attribute of the model inside it (``Glm54Model``). A worker
    whose model does not keep one is not a loop stage. What it keeps has to be
    the pipeline itself: a stand-in for a model (a mock) answers to any name.
    """
    from vllm_ascend.models.glm54.model import LoopPipeline

    for module in (model, getattr(model, "model", None)):
        if isinstance(getattr(module, "loop_pipeline", None), LoopPipeline):
            return module
    return None


class Pending:
    """A microbatch that was started ahead of its turn."""

    def __init__(self, scheduler_output, ran, number):
        self.scheduler_output = scheduler_output
        self.ran = ran  # whether its first trip ran (a step without tokens has nothing to run)
        self.sample = None  # its place among the steps with tokens, which are sampled in that order
        self.number = number  # its position among the steps this stage has seen, for the trip log


class LoopStage:
    """Drives one stage of a loop shared by several stages; see the module docstring."""

    NOTHING, SAMPLING, STEP = 0, 1, 2  # what the first stage found on the queue ahead of the current turn

    def __init__(self, worker, queue, send, receive, *, post, take, first_rank, rank, loop_stages, run=None):
        """``worker`` runs the forwards: ``forward_step``, ``take_handoff`` and ``blank_handoff``.

        ``queue`` is the engine's queue of calls for this worker, with ``readable``
        and ``dequeue``. ``send`` and ``receive`` carry a microbatch between the loop
        stages. A notice goes by ``post``, which returns without waiting for the
        peer, and comes back by ``take``: the two are a pair and travel on their
        own stream, apart from what ``send`` and ``receive`` carry. ``run`` is how
        to run a call taken off the queue ahead of its turn; by default it is a
        plain call on ``worker``.
        """
        self.worker, self.queue, self.send, self.receive = worker, queue, send, receive
        self.post, self.take = post, take
        self.run = run if run is not None else self._call
        self._posted = []  # notices sent without waiting, kept until the next ones have been sent
        self.rank, self.first = rank, rank == first_rank
        self.first_rank, self.last = first_rank, first_rank + loop_stages - 1
        self.later = [other for other in range(first_rank, self.last + 1) if other > rank]
        self.previous = None if self.first else rank - 1
        self.pending = None  # the microbatch whose turn it is: started ahead, not handed on
        self.token_steps, self.samples = 0, 0  # steps with tokens started; sampling calls answered
        self.steps = 0
        self._held, self._following = [], None  # what the last look ahead took off the queue
        self._serving = False  # while running a call taken ahead: its sampling is this turn's own
        self.ahead = False  # whether a microbatch has been started ahead of its turn yet
        self.ring_place = True  # whether the current turn's place in the ring of sampled tokens is still to take

    @property
    def pipeline(self):
        return self.worker.pipeline

    def execute(self, scheduler_output):
        """The engine's ``execute_model`` call for ``scheduler_output``."""
        # A turn has a place in the ring of sampled tokens, taken by its first forward. When the step
        # is started here, that is the step's own first trip, which runs before ``_turn``.
        self.ring_place = True
        self._announce(scheduler_output.total_num_scheduled_tokens > 0)
        if self.pending is None:
            self._start(scheduler_output)
        elif self.pending.scheduler_output is not scheduler_output:
            raise RuntimeError("GLM-5.4 loop stage was started on a different step than the engine asks for")
        self._turn()

    def finish_ahead(self):
        """Before the engine's ``sample_tokens`` call of a step: that step's second trip, if it has not run.

        The runner samples from the batch its last forward prepared, so nothing of a later step may
        run first. The call is for the ``self.samples``-th step that has tokens, the steps being
        sampled in order: when that is the microbatch started ahead, its second trip runs here;
        when it is the one handed on already, the runner's last forward is the right one.
        """
        if self._serving:  # a sampling call this stage is running itself: not another step's
            return
        number, self.samples = self.samples, self.samples + 1
        pending = self.pending
        if pending is None or pending.sample != number:
            return
        self._announce(sampled=False)
        # The step was started in an earlier turn, which took that turn's place in the ring of sampled
        # tokens. This turn has its own, taken by its first forward.
        self.ring_place = True
        self._turn()

    def _announce(self, sampled):
        """Looks ahead for the next step, or learns from the first stage whether to, and takes the calls up to it.

        ``sampled`` says whether the queue starts with the current step's sampling call.
        """
        self._held, self._following = [], None
        found, held = self.NOTHING, []
        if self.first:
            if sampled:
                if not self.queue.readable():
                    self._tell(self.NOTHING)
                    return
                request = self.queue.dequeue()
                if call_of(request)[0] == "execute_model":
                    # A step with tokens whose sampling call is not next is one whose sampling the
                    # engine defers until an earlier step's output is in; its call would then be
                    # paired with the wrong microbatch.
                    raise RuntimeError(
                        "GLM-5.4 loop pipelining needs each step's sampling call right after its "
                        "forward call; deferred sampling (structured output) is not supported"
                    )
                held.append(request)
                found = self.SAMPLING
            while self.queue.readable():
                request = self.queue.dequeue()
                if call_of(request)[0] == "execute_model":
                    self._following = call_of(request)[1][0]
                    found = self.STEP
                    break
                held.append(request)
            self._held = held
            self._tell(found)
        elif (found := self.take(self.first_rank)["look_ahead"]) != self.NOTHING:
            if found == self.SAMPLING or sampled:
                held.append(self.queue.dequeue())
            if found == self.STEP:
                while call_of(request := self.queue.dequeue())[0] != "execute_model":
                    held.append(request)
                self._following = call_of(request)[1][0]
            self._held = held

    def _call(self, request):
        method, args = call_of(request)
        getattr(self.worker, method)(*args)

    def _tell(self, found):
        # Not waited for: the first stage must get on with the next microbatch's first trip
        # whether or not the last stage has finished the microbatch before.

        for rank in self.later:
            self._posted.append(self.post({"look_ahead": found}, rank))
        for handle in self._posted[: -len(self.later)]:
            handle.wait()
        del self._posted[: -len(self.later)]

    def _turn(self):
        """Starts the next microbatch if issued, hands the current one on, runs the calls taken ahead."""
        following, held, self._following, self._held = self._following, self._held, None, []
        pending, self.pending = self.pending, None
        if pending is None:
            raise RuntimeError("GLM-5.4 loop stage has no microbatch to hand on")
        tokens = 0 if following is None else following.total_num_scheduled_tokens
        if tokens:
            # The next microbatch's first trip goes before the current one's second trip: that is the overlap.
            if not self.ahead:
                logger.info("GLM-5.4 loop stage (pipeline rank %d) runs a microbatch ahead of its turn", self.rank)
                self.ahead = True
            self._start(following)
        self._complete(pending)
        self._serving = True
        try:
            for request in held:
                self.run(request)
                self.samples += call_of(request)[0] == "sample_tokens"
        finally:
            self._serving = False
        if following is not None and not tokens:
            # A step without tokens has nothing to overlap. Its call was taken ahead, so run it here,
            # after this step's sampling, where the engine would have had it run.
            # Its own engine step, so its own place in the ring of sampled tokens.
            self.worker.forward_step(following, None, hand_off=False, ring=True)

    def _start(self, scheduler_output):
        """The first trip of ``scheduler_output``."""
        ring, self.ring_place = self.ring_place, False
        self.steps += 1
        ran = scheduler_output.total_num_scheduled_tokens > 0
        self.pending = Pending(scheduler_output, ran, self.steps)
        if not ran:
            return
        self.pending.sample, self.token_steps = self.token_steps, self.token_steps + 1
        worker, pipeline = self.worker, self.pipeline
        if self.first:
            # The stage before the loop has finished this step already.
            handoff = worker.take_handoff()
        else:
            # The previous loop stage sends its first trip on the loop's own channel: the engine's
            # hand-off for this step carries the second trip, one turn later.
            handoff = worker.blank_handoff()
            incoming = self.receive(self.previous)
            if pipeline.wants_table:
                incoming["topk_indices"] = self.receive(self.previous)["topk_indices"]
            pipeline.input = incoming
        pipeline.phase = (pipeline.TRIP1, self.steps)
        try:
            worker.forward_step(scheduler_output, handoff, hand_off=False, early=True, ring=ring)
        finally:
            pipeline.phase = None
        if self.steps not in pipeline.states:
            raise RuntimeError("GLM-5.4 loop stage's first trip left nothing to resume")

    def _complete(self, pending):
        """The second trip of a microbatch started ahead, handed on as the step's own result."""
        worker, pipeline = self.worker, self.pipeline
        ring, self.ring_place = self.ring_place, False
        if not pending.ran:
            worker.forward_step(pending.scheduler_output, None, hand_off=False, ring=ring)
            return
        if self.first:
            # The last loop stage's gate for this microbatch was asked for when this microbatch's
            # first trip ran; the model waits for it where it needs it.
            handoff = worker.blank_handoff()
        else:
            # The last stage, and with the loop on more than two stages the ones in between, go on with
            # what the stage before ran in the second cycle: it is this step's hand-off.
            pipeline.input = None
            handoff = worker.take_handoff()
        pipeline.phase = (pipeline.TRIP2, pending.number)
        try:
            worker.forward_step(pending.scheduler_output, handoff, hand_off=True, second=True, ring=ring)
        finally:
            pipeline.phase = None
        if pending.number in pipeline.states:
            raise RuntimeError("GLM-5.4 loop stage did not resume the microbatch it suspended")
