REPRODUCE_COMMAND=/usr/local/python3.11.10/bin/python3 /home/w00919836/workspace-a5-transport/scp-opt/tmp/inspect_npugraphex_multistream.py
TORCH_VERSION=2.10.0+cpu
TORCH_NPU_VERSION=2.10.0.post1.dev20260528
TORCHAIR_VERSION=<unknown>
BACKEND=<function _exec at 0xfffd85d35c60>
BACKEND_MODULE=torch_npu.dynamo
BACKEND_SOURCE=/usr/local/python3.11.10/lib/python3.11/site-packages/torch_npu/dynamo/__init__.py
SEARCH_ROOTS=/usr/local/python3.11.10/lib/python3.11/site-packages/torch_npu,/usr/local/python3.11.10/lib/python3.11/site-packages/torch_npu/dynamo/torchair
SOURCE_MATCH=/usr/local/python3.11.10/lib/python3.11/site-packages/torch_npu/dynamo/npugraph_ex/_acl_concrete_graph/fx2acl_converter.py

--- /usr/local/python3.11.10/lib/python3.11/site-packages/torch_npu/dynamo/npugraph_ex/_acl_concrete_graph/fx2acl_converter.py:25 ---
    1: import logging
    2: import warnings
    3: from collections import OrderedDict
    4: from contextlib import contextmanager
    5: from typing import List, Any, Dict, Tuple, Union
    6: 
    7: import sympy
    8: import torch
    9: from packaging import version
   10: from torch import fx
   11: from torch.fx.node import Argument, Target
   12: 
   13: try:
   14:     from torch._dynamo.allowed_functions import is_builtin_callable
   15: except ModuleNotFoundError:
   16:     from torch._dynamo.trace_rules import is_builtin_callable
   17: 
   18: from npugraph_ex.configs.compiler_config import CompilerConfig
   19: from npugraph_ex.core._concrete_graph import ConcreteGraphBase, ValuePack
   20: from npugraph_ex.core.utils import logger
   21: from npugraph_ex._utils.path_manager import PathManager
   22: from npugraph_ex._utils.graph_utils import debug_compare_fx_graphs
   23: from npugraph_ex._acl_concrete_graph.acl_graph import AclGraph, AclGraphCacheInfo, is_sym
   24: from npugraph_ex._acl_concrete_graph.acl_graph_cache_utils import SerializableGraphModule
   25: from npugraph_ex._acl_concrete_graph.graph_pass import (apply_event_closure_with_multi_stream, apply_event_record,
   26:                                                         replace_core_limit_nodes)
   27: from npugraph_ex._acl_concrete_graph.utils import insert_save_npugraph_tensor
   28: 
   29: try:
   30:     from torch._inductor.fx_passes.post_grad import decompose_auto_functionalized
   31: 
   32:     @debug_compare_fx_graphs(pass_name="decompose_auto_functionalized")
   33:     def _optimize_decompose_auto_functionalized(fx_graph: fx.GraphModule):
   34:         return decompose_auto_functionalized(fx_graph.graph)
   35: except ImportError:
   36:     decompose_auto_functionalized = None
   37:     logger.debug("function[decompose_auto_functionalized] is not support on torch < 2.6")
   38: 
   39: 
   40: aten = torch.ops.aten
   41: 
   42: 
   43: class AclConcreteGraph(ConcreteGraphBase):
   44:     """
   45:     AclConcreteGraph represents a concrete computation graph optimized for Ascend NPU devices.
   46:     It extends the base ConcreteGraphBase to provide ACL-specific compilation and execution capabilities.
   47: 
   48:     Args:
   49:         config (CompilerConfig): Configuration object for compiler settings.
   50:         name (str, optional): Name of the graph. Defaults to "graph".
   51:         pool (Optional[Any], optional): Memory pool handle for ACL operations. Defaults to None.
   52:         stream (Optional[Any], optional): Execution stream for asynchronous operations. Defaults to None.
   53:         capture_error_mode (str, optional): Error handling mode during graph capture. Defaults to "global".
   54:         num_warmup_iters (int, optional): Number of warm-up iterations before capturing the graph. Defaults to 0.
   55:     """

--- /usr/local/python3.11.10/lib/python3.11/site-packages/torch_npu/dynamo/npugraph_ex/_acl_concrete_graph/fx2acl_converter.py:236 ---
  206:         """
  207:         return self.graph.compile(*args, **kwargs)
  208: 
  209:     def optimize_graph_without_runtime(self, *sample_args, observer=None, aot_gm=None):
  210:         """
  211:         Optimizes the computation graph without relying on runtime information.
  212:         This includes passes like re-inplacing in-place operations and dynamic workspace handling.
  213: 
  214:         Args:
  215:             *sample_args: Sample input arguments for tracing and optimization.
  216:         """
  217:         from npugraph_ex._utils.graph_utils import _compare_fx_graphs
  218:         logger.debug('begin graph optimization for graph: %s', id(self.fx_graph.graph))
  219:         if self.config.use_graph_pool is not None:
  220:             # When a custom memory pool is provided by the user, avoid reusing it within the same FX graph
  221:             # or across multiple FX graphs. Enabling reuse would lead to stale storage persisting across
  222:             # different FX graphs, creating a maintenance nightmare. Specifically, outputs that remain alive
  223:             # after a graph replay can be passed to a user via an aclgraph captured from another FX context,
  224:             # which will cause unpredictable errors. Reusing inputs is safe because they are no longer alive
  225:             # by the time a subsequent aclgraph executes.
  226:             self.config.reuse_graph_pool_in_same_fx = False
  227: 
  228:         if self.config.remove_cat_ops:
  229:             from npugraph_ex._acl_concrete_graph.cat_optimization import optimize_cat_with_out_tensor
  230:             optimize_cat_with_out_tensor(self.fx_graph)
  231:             observer.dump_gm(self.fx_graph, "graph_after_remove_cat_ops")
  232: 
  233:         # _stream_scope_enter_nodes_dict is initilized as an empty dict,
  234:         # _stream_scope_exit_nodes_list is initialized as an empty list. Both of them will not be None.
  235:         multi_stream_enabled, _stream_scope_enter_nodes_dict, _stream_scope_exit_nodes_list = \
  236:         apply_event_closure_with_multi_stream(self.fx_graph, self.fx_graph_name,
  237:                                               self._aclgraph_cache_info.tagged_event_names,
  238:                                               self._aclgraph_cache_info.user_stream_label,
  239:                                               self._aclgraph_cache_info.user_stream_info)
  240:         observer.dump_gm(self.fx_graph, "graph_after_apply_event_closure_with_multi_stream")
  241: 
  242:         logger.debug('after apply_stream_event_closure optimization, '
  243:                      'multi_stream_enabled is %s.', multi_stream_enabled)
  244: 
  245:         apply_event_record(self.fx_graph)
  246:         observer.dump_gm(self.fx_graph, "graph_after_apply_event_record")
  247: 
  248:         # record all the tagged events info
  249:         from npugraph_ex._acl_concrete_graph.graph_pass import _GLOBAL_SCOPE_TAG_TO_EVENT
  250:         for k, _ in _GLOBAL_SCOPE_TAG_TO_EVENT.items():
  251:             if k not in self._aclgraph_cache_info.tagged_event_names:
  252:                 self._aclgraph_cache_info.tagged_event_names.append(k)
  253:         logger.debug("ALL the recorded tagged event names are: [%s]", self._aclgraph_cache_info.tagged_event_names)
  254: 
  255:         # graph optimization passes here
  256:         # Note: this pass need sample args to run in FakeTensor mode, any pass modifies ops without meta registration
  257:         # should run after it.
  258:         _wrap_eliminate_dead_code = debug_compare_fx_graphs(self.fx_graph.graph.eliminate_dead_code, pass_name="eliminate_dead_code")
  259:         _wrap_eliminate_dead_code()
  260:         observer.dump_gm(self.fx_graph, "graph_after_eliminate_dead_code")
  261: 
  262:         if self.config.inplace_pass:
  263:             logger.debug("Start to process reinplace inplaceable ops fx pass for graph: %s", self.fx_graph_name)
  264:             from npugraph_ex._acl_concrete_graph.graph_pass import _reinplace_inplaceable_ops_pass
  265:             _reinplace_inplaceable_ops_pass(self.fx_graph, multi_stream_enabled, *sample_args)
  266:             observer.dump_gm(self.fx_graph, "graph_after_reinplace_inplaceable_ops_pass")
SOURCE_MATCH=/usr/local/python3.11.10/lib/python3.11/site-packages/torch_npu/dynamo/npugraph_ex/_acl_concrete_graph/graph_pass.py

--- /usr/local/python3.11.10/lib/python3.11/site-packages/torch_npu/dynamo/npugraph_ex/_acl_concrete_graph/graph_pass.py:604 ---
  574: 
  575: def _create_event_by_name(name: str):
  576:     global _GLOBAL_SCOPE_TAG_TO_EVENT
  577:     with _GLOBAL_EVENT_LOCK:
  578:         if name not in _GLOBAL_SCOPE_TAG_TO_EVENT.keys():
  579:             new_event = torch.npu.Event()
  580:             _GLOBAL_SCOPE_TAG_TO_EVENT[name] = new_event
  581:             logger.debug(f"[Multi-stream] Created new event {new_event} with key '{name}'.")
  582: 
  583: 
  584: def _extract_user_stream_info(keys, values, user_stream_info, stream_label) -> Dict[str, int]:
  585:     """Extract stream info from scope_enter args.
  586: 
  587:     keys: ["_user_stream_label", "_user_stream_priority", "_user_stream_id", "_user_stream_device_index"]
  588:     values: [label, priority, stream_id, device_index, device_type]
  589:     """
  590:     info = {}
  591:     for i, key in enumerate(keys):
  592:         if i < len(values):
  593:             if key == "_user_stream_id":
  594:                 info["stream_id"] = int(values[i])
  595:             elif key == "_user_stream_device_index":
  596:                 info["device_index"] = int(values[i])
  597:             elif key == "_user_stream_device_type":
  598:                 info["device_type"] = int(values[i])
  599:     if info:
  600:         user_stream_info[stream_label] = info
  601:         logger.debug(f"Collected stream info for label {stream_label}: {info}")
  602: 
  603: 
  604: @debug_compare_fx_graphs(pass_name="apply_event_closure_with_multi_stream")  # nosec B106
  605: def apply_event_closure_with_multi_stream(
  606:     graph_module: fx.GraphModule,
  607:     graph_name: str,
  608:     tagged_event_names: List[str],
  609:     user_stream_label: Set[str],
  610:     user_stream_info: Dict[str, Dict],
  611: ):
  612:     stream_scope_enter_nodes_dict = {}
  613:     stream_scope_exit_nodes_list = []
  614:     scope_enter_nodes_stack: List[fx.Node] = []
  615:     # 用户通过post_grad_custom_pre_pass自定义pass写的stream不会带stream_id，仍然需要帮用户创建流，并且在对应位置插入闭环event
  616:     user_pass_stream_enter_node_map = {}
  617:     user_pass_stream_exit_node_map = {}
  618: 
  619:     for node in graph_module.graph.nodes:
  620:         if str(node.target) == "npugraph_ex.scope_enter.default":
  621:             node.kwargs = {**node.kwargs, 'need_execute': True}
  622:             if len(node.args) > 0 and '_user_stream_label' in node.args[0]:
  623:                 # When 'args[0]' of npugraph_ex.scope_enter.default includes the string '_user_stream_label',
  624:                 # there must be an 'args[1]' to store value associated with that key.
  625:                 # We store that value for later stream switch.
  626:                 # Use a set for storage to eliminate duplicate values.
  627:                 stream_label = _get_stream_label(node)
  628:                 user_stream_label.add(stream_label)
  629:                 stream_scope_enter_nodes_dict[node.name] = stream_label
  630:                 if "_user_stream_id" not in node.args[0] and stream_label not in user_pass_stream_enter_node_map:
  631:                     user_pass_stream_enter_node_map[stream_label] = node
  632: 
  633:                 # Extract stream info from scope_enter args
  634:                 if len(node.args) >= 2:
SOURCE_MATCH=/usr/local/python3.11.10/lib/python3.11/site-packages/torch_npu/dynamo/torchair/_acl_concrete_graph/fx2acl_converter.py

--- /usr/local/python3.11.10/lib/python3.11/site-packages/torch_npu/dynamo/torchair/_acl_concrete_graph/fx2acl_converter.py:24 ---
    1: import logging
    2: import warnings
    3: from collections import OrderedDict
    4: from contextlib import contextmanager
    5: from typing import List, Any, Dict, Tuple, Union
    6: 
    7: import sympy
    8: import torch
    9: from packaging import version
   10: from torch import fx
   11: from torch.fx.node import Argument, Target
   12: 
   13: try:
   14:     from torch._dynamo.allowed_functions import is_builtin_callable
   15: except ModuleNotFoundError:
   16:     from torch._dynamo.trace_rules import is_builtin_callable
   17: 
   18: from torchair.configs.compiler_config import CompilerConfig
   19: from torchair.core._concrete_graph import ConcreteGraphBase, ValuePack
   20: from torchair.core.utils import logger
   21: from torchair._utils.path_manager import PathManager
   22: from torchair._acl_concrete_graph.acl_graph import AclGraph, AclGraphCacheInfo, is_sym
   23: from torchair._acl_concrete_graph.acl_graph_cache_utils import SerializableGraphModule
   24: from torchair._acl_concrete_graph.graph_pass import apply_event_closure_with_multi_stream
   25: from torchair._acl_concrete_graph.graph_pass import apply_event_record, replace_core_limit_nodes
   26: from torchair._acl_concrete_graph.utils import insert_save_npugraph_tensor
   27: 
   28: try:
   29:     from torch._inductor.fx_passes.post_grad import decompose_auto_functionalized
   30:     from torchair._utils.graph_utils import debug_compare_fx_graphs
   31: 
   32:     @debug_compare_fx_graphs(pass_name="decompose_auto_functionalized")
   33:     def _optimize_decompose_auto_functionalized(fx_graph: fx.GraphModule):
   34:         return decompose_auto_functionalized(fx_graph.graph)
   35: except ImportError:
   36:     decompose_auto_functionalized = None
   37:     logger.debug("function[decompose_auto_functionalized] is not support on torch < 2.6")
   38: 
   39: 
   40: aten = torch.ops.aten
   41: 
   42: 
   43: class AclConcreteGraph(ConcreteGraphBase):
   44:     """
   45:     AclConcreteGraph represents a concrete computation graph optimized for Ascend NPU devices.
   46:     It extends the base ConcreteGraphBase to provide ACL-specific compilation and execution capabilities.
   47: 
   48:     Args:
   49:         config (CompilerConfig): Configuration object for compiler settings.
   50:         name (str, optional): Name of the graph. Defaults to "graph".
   51:         pool (Optional[Any], optional): Memory pool handle for ACL operations. Defaults to None.
   52:         stream (Optional[Any], optional): Execution stream for asynchronous operations. Defaults to None.
   53:         capture_error_mode (str, optional): Error handling mode during graph capture. Defaults to "global".
   54:         num_warmup_iters (int, optional): Number of warm-up iterations before capturing the graph. Defaults to 0.

--- /usr/local/python3.11.10/lib/python3.11/site-packages/torch_npu/dynamo/torchair/_acl_concrete_graph/fx2acl_converter.py:248 ---
  218:         """
  219:         return self.graph.compile(*args, **kwargs)
  220: 
  221:     def optimize_graph_without_runtime(self, *sample_args, observer=None, aot_gm=None):
  222:         """
  223:         Optimizes the computation graph without relying on runtime information.
  224:         This includes passes like re-inplacing in-place operations and dynamic workspace handling.
  225: 
  226:         Args:
  227:             *sample_args: Sample input arguments for tracing and optimization.
  228:         """
  229:         from torchair._utils.graph_utils import _compare_fx_graphs
  230:         logger.debug('begin graph optimization for graph: %s', id(self.fx_graph.graph))
  231:         if self.config.aclgraph_config.use_custom_pool is not None:
  232:             # When a custom memory pool is provided by the user, avoid reusing it within the same FX graph
  233:             # or across multiple FX graphs. Enabling reuse would lead to stale storage persisting across
  234:             # different FX graphs, creating a maintenance nightmare. Specifically, outputs that remain alive
  235:             # after a graph replay can be passed to a user via an aclgraph captured from another FX context,
  236:             # which will cause unpredictable errors. Reusing inputs is safe because they are no longer alive
  237:             # by the time a subsequent aclgraph executes.
  238:             self.config.debug.aclgraph.disable_mempool_reuse_in_same_fx = True
  239: 
  240:         if self.config.debug.aclgraph.remove_cat_ops:
  241:             from torchair._acl_concrete_graph.cat_optimization import optimize_cat_with_out_tensor
  242:             optimize_cat_with_out_tensor(self.fx_graph)
  243:             observer.dump_gm(self.fx_graph, "graph_after_remove_cat_ops")
  244: 
  245:         # _stream_scope_enter_nodes_dict is initilized as an empty dict,
  246:         # _stream_scope_exit_nodes_list is initialized as an empty list. Both of them will not be None.
  247:         multi_stream_enabled, _stream_scope_enter_nodes_dict, _stream_scope_exit_nodes_list = \
  248:         apply_event_closure_with_multi_stream(self.fx_graph, self.fx_graph_name,
  249:                                               self._aclgraph_cache_info.tagged_event_names,
  250:                                               self._aclgraph_cache_info.user_stream_label,
  251:                                               self._aclgraph_cache_info.user_stream_info)
  252:         observer.dump_gm(self.fx_graph, "graph_after_apply_event_closure_with_multi_stream")
  253: 
  254:         logger.debug('after apply_stream_event_closure optimization, '
  255:                      'multi_stream_enabled is %s.', multi_stream_enabled)
  256: 
  257:         apply_event_record(self.fx_graph)
  258:         observer.dump_gm(self.fx_graph, "graph_after_apply_event_record")
  259: 
  260:         # record all the tagged events info
  261:         from torchair._acl_concrete_graph.graph_pass import _GLOBAL_SCOPE_TAG_TO_EVENT
  262:         for k, _ in _GLOBAL_SCOPE_TAG_TO_EVENT.items():
  263:             if k not in self._aclgraph_cache_info.tagged_event_names:
  264:                 self._aclgraph_cache_info.tagged_event_names.append(k)
  265:         logger.debug("ALL the recorded tagged event names are: [%s]", self._aclgraph_cache_info.tagged_event_names)
  266: 
  267:         # graph optimization passes here
  268:         # Note: this pass need sample args to run in FakeTensor mode, any pass modifies ops without meta registration
  269:         # should run after it.
  270:         _wrap_eliminate_dead_code = debug_compare_fx_graphs(self.fx_graph.graph.eliminate_dead_code, pass_name="eliminate_dead_code")
  271:         _wrap_eliminate_dead_code()
  272:         observer.dump_gm(self.fx_graph, "graph_after_eliminate_dead_code")
  273: 
  274:         if not self.config.debug.aclgraph.disable_reinplace_inplaceable_ops_pass:
  275:             logger.debug("Start to process reinplace inplaceable ops fx pass for graph: %s", self.fx_graph_name)
  276:             from torchair._acl_concrete_graph.graph_pass import _reinplace_inplaceable_ops_pass
  277:             _reinplace_inplaceable_ops_pass(self.fx_graph, multi_stream_enabled, *sample_args)
  278:             observer.dump_gm(self.fx_graph, "graph_after_reinplace_inplaceable_ops_pass")
SOURCE_MATCH=/usr/local/python3.11.10/lib/python3.11/site-packages/torch_npu/dynamo/torchair/_acl_concrete_graph/graph_pass.py

--- /usr/local/python3.11.10/lib/python3.11/site-packages/torch_npu/dynamo/torchair/_acl_concrete_graph/graph_pass.py:612 ---
  582: 
  583: def _create_event_by_name(name: str):
  584:     global _GLOBAL_SCOPE_TAG_TO_EVENT
  585:     with _GLOBAL_EVENT_LOCK:
  586:         if name not in _GLOBAL_SCOPE_TAG_TO_EVENT.keys():
  587:             new_event = torch.npu.Event()
  588:             _GLOBAL_SCOPE_TAG_TO_EVENT[name] = new_event
  589:             logger.debug(f"[Multi-stream] Created new event {new_event} with key '{name}'.")
  590: 
  591: 
  592: def _extract_user_stream_info(keys, values, user_stream_info, stream_label) -> Dict[str, int]:
  593:     """Extract stream info from scope_enter args.
  594: 
  595:     keys: ["_user_stream_label", "_user_stream_priority", "_user_stream_id", "_user_stream_device_index"]
  596:     values: [label, priority, stream_id, device_index, device_type]
  597:     """
  598:     info = {}
  599:     for i, key in enumerate(keys):
  600:         if i < len(values):
  601:             if key == "_user_stream_id":
  602:                 info["stream_id"] = int(values[i])
  603:             elif key == "_user_stream_device_index":
  604:                 info["device_index"] = int(values[i])
  605:             elif key == "_user_stream_device_type":
  606:                 info["device_type"] = int(values[i])
  607:     if info:
  608:         user_stream_info[stream_label] = info
  609:         logger.debug(f"Collected stream info for label {stream_label}: {info}")
  610: 
  611: 
  612: @debug_compare_fx_graphs(pass_name="apply_event_closure_with_multi_stream")
  613: def apply_event_closure_with_multi_stream(graph_module: fx.GraphModule, graph_name: str, tagged_event_names: List[str],
  614:                                           user_stream_label: Set[str], user_stream_info: Dict[str, Dict]):
  615:     stream_scope_enter_nodes = []
  616:     stream_scope_exit_nodes = []
  617:     stream_scope_enter_nodes_dict = {}
  618:     stream_scope_exit_nodes_list = []
  619:     scope_enter_nodes_stack: List[fx.Node] = []
  620:     for node in graph_module.graph.nodes:
  621:         if str(node.target) == "air.scope_enter.default":
  622:             node.kwargs = {**node.kwargs, 'need_execute': True}
  623:             if len(node.args) > 0 and '_user_stream_label' in node.args[0]:
  624:                 stream_scope_enter_nodes.append(node)
  625:                 # When 'args[0]' of air.scope_enter.default includes the string '_user_stream_label',
  626:                 # there must be an 'args[1]' to store value associated with that key.
  627:                 # We store that value for later stream switch.
  628:                 # Use a set for storage to eliminate duplicate values.
  629:                 stream_label = node.args[1][0]
  630:                 user_stream_label.add(stream_label)
  631:                 stream_scope_enter_nodes_dict[node.name] = stream_label
  632: 
  633:                 # Extract stream info from scope_enter args
  634:                 if len(node.args) >= 2:
  635:                     _extract_user_stream_info(node.args[0], node.args[1], user_stream_info, stream_label)
  636:                     
  637:             scope_enter_nodes_stack.append(node)
  638:         elif str(node.target) == "air.scope_exit.default":
  639:             node.kwargs = {**node.kwargs, 'need_execute': True}
  640:             if (len(scope_enter_nodes_stack) > 0 and len(scope_enter_nodes_stack[-1].args) > 0 and
  641:                     '_user_stream_label' in scope_enter_nodes_stack[-1].args[0]):
  642:                 stream_scope_exit_nodes.append(node)
SOURCE_MATCH=/usr/local/python3.11.10/lib/python3.11/site-packages/torch_npu/dynamo/torchair/_acl_concrete_graph/fx2acl_converter.py

--- /usr/local/python3.11.10/lib/python3.11/site-packages/torch_npu/dynamo/torchair/_acl_concrete_graph/fx2acl_converter.py:24 ---
    1: import logging
    2: import warnings
    3: from collections import OrderedDict
    4: from contextlib import contextmanager
    5: from typing import List, Any, Dict, Tuple, Union
    6: 
    7: import sympy
    8: import torch
    9: from packaging import version
   10: from torch import fx
   11: from torch.fx.node import Argument, Target
   12: 
   13: try:
   14:     from torch._dynamo.allowed_functions import is_builtin_callable
   15: except ModuleNotFoundError:
   16:     from torch._dynamo.trace_rules import is_builtin_callable
   17: 
   18: from torchair.configs.compiler_config import CompilerConfig
   19: from torchair.core._concrete_graph import ConcreteGraphBase, ValuePack
   20: from torchair.core.utils import logger
   21: from torchair._utils.path_manager import PathManager
   22: from torchair._acl_concrete_graph.acl_graph import AclGraph, AclGraphCacheInfo, is_sym
   23: from torchair._acl_concrete_graph.acl_graph_cache_utils import SerializableGraphModule
   24: from torchair._acl_concrete_graph.graph_pass import apply_event_closure_with_multi_stream
   25: from torchair._acl_concrete_graph.graph_pass import apply_event_record, replace_core_limit_nodes
   26: from torchair._acl_concrete_graph.utils import insert_save_npugraph_tensor
   27: 
   28: try:
   29:     from torch._inductor.fx_passes.post_grad import decompose_auto_functionalized
   30:     from torchair._utils.graph_utils import debug_compare_fx_graphs
   31: 
   32:     @debug_compare_fx_graphs(pass_name="decompose_auto_functionalized")
   33:     def _optimize_decompose_auto_functionalized(fx_graph: fx.GraphModule):
   34:         return decompose_auto_functionalized(fx_graph.graph)
   35: except ImportError:
   36:     decompose_auto_functionalized = None
   37:     logger.debug("function[decompose_auto_functionalized] is not support on torch < 2.6")
   38: 
   39: 
   40: aten = torch.ops.aten
   41: 
   42: 
   43: class AclConcreteGraph(ConcreteGraphBase):
   44:     """
   45:     AclConcreteGraph represents a concrete computation graph optimized for Ascend NPU devices.
   46:     It extends the base ConcreteGraphBase to provide ACL-specific compilation and execution capabilities.
   47: 
   48:     Args:
   49:         config (CompilerConfig): Configuration object for compiler settings.
   50:         name (str, optional): Name of the graph. Defaults to "graph".
   51:         pool (Optional[Any], optional): Memory pool handle for ACL operations. Defaults to None.
   52:         stream (Optional[Any], optional): Execution stream for asynchronous operations. Defaults to None.
   53:         capture_error_mode (str, optional): Error handling mode during graph capture. Defaults to "global".
   54:         num_warmup_iters (int, optional): Number of warm-up iterations before capturing the graph. Defaults to 0.

--- /usr/local/python3.11.10/lib/python3.11/site-packages/torch_npu/dynamo/torchair/_acl_concrete_graph/fx2acl_converter.py:248 ---
  218:         """
  219:         return self.graph.compile(*args, **kwargs)
  220: 
  221:     def optimize_graph_without_runtime(self, *sample_args, observer=None, aot_gm=None):
  222:         """
  223:         Optimizes the computation graph without relying on runtime information.
  224:         This includes passes like re-inplacing in-place operations and dynamic workspace handling.
  225: 
  226:         Args:
  227:             *sample_args: Sample input arguments for tracing and optimization.
  228:         """
  229:         from torchair._utils.graph_utils import _compare_fx_graphs
  230:         logger.debug('begin graph optimization for graph: %s', id(self.fx_graph.graph))
  231:         if self.config.aclgraph_config.use_custom_pool is not None:
  232:             # When a custom memory pool is provided by the user, avoid reusing it within the same FX graph
  233:             # or across multiple FX graphs. Enabling reuse would lead to stale storage persisting across
  234:             # different FX graphs, creating a maintenance nightmare. Specifically, outputs that remain alive
  235:             # after a graph replay can be passed to a user via an aclgraph captured from another FX context,
  236:             # which will cause unpredictable errors. Reusing inputs is safe because they are no longer alive
  237:             # by the time a subsequent aclgraph executes.
  238:             self.config.debug.aclgraph.disable_mempool_reuse_in_same_fx = True
  239: 
  240:         if self.config.debug.aclgraph.remove_cat_ops:
  241:             from torchair._acl_concrete_graph.cat_optimization import optimize_cat_with_out_tensor
  242:             optimize_cat_with_out_tensor(self.fx_graph)
  243:             observer.dump_gm(self.fx_graph, "graph_after_remove_cat_ops")
  244: 
  245:         # _stream_scope_enter_nodes_dict is initilized as an empty dict,
  246:         # _stream_scope_exit_nodes_list is initialized as an empty list. Both of them will not be None.
  247:         multi_stream_enabled, _stream_scope_enter_nodes_dict, _stream_scope_exit_nodes_list = \
  248:         apply_event_closure_with_multi_stream(self.fx_graph, self.fx_graph_name,
  249:                                               self._aclgraph_cache_info.tagged_event_names,
  250:                                               self._aclgraph_cache_info.user_stream_label,
  251:                                               self._aclgraph_cache_info.user_stream_info)
  252:         observer.dump_gm(self.fx_graph, "graph_after_apply_event_closure_with_multi_stream")
  253: 
  254:         logger.debug('after apply_stream_event_closure optimization, '
  255:                      'multi_stream_enabled is %s.', multi_stream_enabled)
  256: 
  257:         apply_event_record(self.fx_graph)
  258:         observer.dump_gm(self.fx_graph, "graph_after_apply_event_record")
  259: 
  260:         # record all the tagged events info
  261:         from torchair._acl_concrete_graph.graph_pass import _GLOBAL_SCOPE_TAG_TO_EVENT
  262:         for k, _ in _GLOBAL_SCOPE_TAG_TO_EVENT.items():
  263:             if k not in self._aclgraph_cache_info.tagged_event_names:
  264:                 self._aclgraph_cache_info.tagged_event_names.append(k)
  265:         logger.debug("ALL the recorded tagged event names are: [%s]", self._aclgraph_cache_info.tagged_event_names)
  266: 
  267:         # graph optimization passes here
  268:         # Note: this pass need sample args to run in FakeTensor mode, any pass modifies ops without meta registration
  269:         # should run after it.
  270:         _wrap_eliminate_dead_code = debug_compare_fx_graphs(self.fx_graph.graph.eliminate_dead_code, pass_name="eliminate_dead_code")
  271:         _wrap_eliminate_dead_code()
  272:         observer.dump_gm(self.fx_graph, "graph_after_eliminate_dead_code")
  273: 
  274:         if not self.config.debug.aclgraph.disable_reinplace_inplaceable_ops_pass:
  275:             logger.debug("Start to process reinplace inplaceable ops fx pass for graph: %s", self.fx_graph_name)
  276:             from torchair._acl_concrete_graph.graph_pass import _reinplace_inplaceable_ops_pass
  277:             _reinplace_inplaceable_ops_pass(self.fx_graph, multi_stream_enabled, *sample_args)
  278:             observer.dump_gm(self.fx_graph, "graph_after_reinplace_inplaceable_ops_pass")
SOURCE_MATCH=/usr/local/python3.11.10/lib/python3.11/site-packages/torch_npu/dynamo/torchair/_acl_concrete_graph/graph_pass.py

--- /usr/local/python3.11.10/lib/python3.11/site-packages/torch_npu/dynamo/torchair/_acl_concrete_graph/graph_pass.py:612 ---
  582: 
  583: def _create_event_by_name(name: str):
  584:     global _GLOBAL_SCOPE_TAG_TO_EVENT
  585:     with _GLOBAL_EVENT_LOCK:
  586:         if name not in _GLOBAL_SCOPE_TAG_TO_EVENT.keys():
  587:             new_event = torch.npu.Event()
  588:             _GLOBAL_SCOPE_TAG_TO_EVENT[name] = new_event
  589:             logger.debug(f"[Multi-stream] Created new event {new_event} with key '{name}'.")
  590: 
  591: 
  592: def _extract_user_stream_info(keys, values, user_stream_info, stream_label) -> Dict[str, int]:
  593:     """Extract stream info from scope_enter args.
  594: 
  595:     keys: ["_user_stream_label", "_user_stream_priority", "_user_stream_id", "_user_stream_device_index"]
  596:     values: [label, priority, stream_id, device_index, device_type]
  597:     """
  598:     info = {}
  599:     for i, key in enumerate(keys):
  600:         if i < len(values):
  601:             if key == "_user_stream_id":
  602:                 info["stream_id"] = int(values[i])
  603:             elif key == "_user_stream_device_index":
  604:                 info["device_index"] = int(values[i])
  605:             elif key == "_user_stream_device_type":
  606:                 info["device_type"] = int(values[i])
  607:     if info:
  608:         user_stream_info[stream_label] = info
  609:         logger.debug(f"Collected stream info for label {stream_label}: {info}")
  610: 
  611: 
  612: @debug_compare_fx_graphs(pass_name="apply_event_closure_with_multi_stream")
  613: def apply_event_closure_with_multi_stream(graph_module: fx.GraphModule, graph_name: str, tagged_event_names: List[str],
  614:                                           user_stream_label: Set[str], user_stream_info: Dict[str, Dict]):
  615:     stream_scope_enter_nodes = []
  616:     stream_scope_exit_nodes = []
  617:     stream_scope_enter_nodes_dict = {}
  618:     stream_scope_exit_nodes_list = []
  619:     scope_enter_nodes_stack: List[fx.Node] = []
  620:     for node in graph_module.graph.nodes:
  621:         if str(node.target) == "air.scope_enter.default":
  622:             node.kwargs = {**node.kwargs, 'need_execute': True}
  623:             if len(node.args) > 0 and '_user_stream_label' in node.args[0]:
  624:                 stream_scope_enter_nodes.append(node)
  625:                 # When 'args[0]' of air.scope_enter.default includes the string '_user_stream_label',
  626:                 # there must be an 'args[1]' to store value associated with that key.
  627:                 # We store that value for later stream switch.
  628:                 # Use a set for storage to eliminate duplicate values.
  629:                 stream_label = node.args[1][0]
  630:                 user_stream_label.add(stream_label)
  631:                 stream_scope_enter_nodes_dict[node.name] = stream_label
  632: 
  633:                 # Extract stream info from scope_enter args
  634:                 if len(node.args) >= 2:
  635:                     _extract_user_stream_info(node.args[0], node.args[1], user_stream_info, stream_label)
  636:                     
  637:             scope_enter_nodes_stack.append(node)
  638:         elif str(node.target) == "air.scope_exit.default":
  639:             node.kwargs = {**node.kwargs, 'need_execute': True}
  640:             if (len(scope_enter_nodes_stack) > 0 and len(scope_enter_nodes_stack[-1].args) > 0 and
  641:                     '_user_stream_label' in scope_enter_nodes_stack[-1].args[0]):
  642:                 stream_scope_exit_nodes.append(node)
NPUGRAPH_EX_SOURCE_PROBE_OK matches=18
