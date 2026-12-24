
/tmp/hisi-l3c-diag.piFnxr/driver.ko:     file format elf64-littleaarch64


Disassembly of section .text:

0000000000000590 <hisi_soc_l3c_do_lock>:
 590:	d503201f 	nop
 594:	d503201f 	nop
 598:	d503233f 	paciasp
 59c:	a9ba7bfd 	stp	x29, x30, [sp, #-96]!
 5a0:	910003fd 	mov	x29, sp
 5a4:	a90153f3 	stp	x19, x20, [sp, #16]
 5a8:	aa0003f4 	mov	x20, x0
 5ac:	a9025bf5 	stp	x21, x22, [sp, #32]
 5b0:	aa0203f6 	mov	x22, x2
 5b4:	a90363f7 	stp	x23, x24, [sp, #48]
 5b8:	a9046bf9 	stp	x25, x26, [sp, #64]
 5bc:	aa0103fa 	mov	x26, x1
 5c0:	b9444000 	ldr	w0, [x0, #1088]
 5c4:	f9422e98 	ldr	x24, [x20, #1112]
 5c8:	7100041f 	cmp	w0, #0x1
 5cc:	54000fc0 	b.eq	7c4 <hisi_soc_l3c_do_lock+0x234>  // b.none
 5d0:	f9421a80 	ldr	x0, [x20, #1072]
 5d4:	eb16001f 	cmp	x0, x22
 5d8:	54000fc8 	b.hi	7d0 <hisi_soc_l3c_do_lock+0x240>  // b.pmore
 5dc:	91109299 	add	x25, x20, #0x424
 5e0:	1400006a 	b	788 <hisi_soc_l3c_do_lock+0x1f8>
 5e4:	52800001 	mov	w1, #0x0                   	// #0
 5e8:	52800020 	mov	w0, #0x1                   	// #1
 5ec:	88e17f20 	casa	w1, w0, [x25]
 5f0:	350010c1 	cbnz	w1, 808 <hisi_soc_l3c_do_lock+0x278>
 5f4:	f9421680 	ldr	x0, [x20, #1064]
 5f8:	f9421e81 	ldr	x1, [x20, #1080]
 5fc:	cb010000 	sub	x0, x0, x1
 600:	eb0002df 	cmp	x22, x0
 604:	540010c8 	b.hi	81c <hisi_soc_l3c_do_lock+0x28c>  // b.pmore
 608:	b9444280 	ldr	w0, [x20, #1088]
 60c:	91104295 	add	x21, x20, #0x410
 610:	d2800013 	mov	x19, #0x0                   	// #0
 614:	34000d00 	cbz	w0, 7b4 <hisi_soc_l3c_do_lock+0x224>
 618:	f9002bfb 	str	x27, [sp, #80]
 61c:	14000005 	b	630 <hisi_soc_l3c_do_lock+0xa0>
 620:	b9844280 	ldrsw	x0, [x20, #1088]
 624:	91000673 	add	x19, x19, #0x1
 628:	eb00027f 	cmp	x19, x0
 62c:	54000c22 	b.cs	7b0 <hisi_soc_l3c_do_lock+0x220>  // b.hs, b.nlast
 630:	aa1303e1 	mov	x1, x19
 634:	aa1503e0 	mov	x0, x21
 638:	94000000 	bl	0 <xa_load>
			638: R_AARCH64_CALL26	xa_load
 63c:	b5ffff20 	cbnz	x0, 620 <hisi_soc_l3c_do_lock+0x90>
 640:	b9844280 	ldrsw	x0, [x20, #1088]
 644:	eb13001f 	cmp	x0, x19
 648:	54000b49 	b.ls	7b0 <hisi_soc_l3c_do_lock+0x220>  // b.plast
 64c:	90000000 	adrp	x0, 0 <kmalloc_caches>
			64c: R_AARCH64_ADR_PREL_PG_HI21	kmalloc_caches+0x20
 650:	d2800202 	mov	x2, #0x10                  	// #16
 654:	5281b801 	mov	w1, #0xdc0                 	// #3520
 658:	f9400000 	ldr	x0, [x0]
			658: R_AARCH64_LDST64_ABS_LO12_NC	kmalloc_caches+0x20
 65c:	94000000 	bl	0 <kmalloc_trace>
			65c: R_AARCH64_CALL26	kmalloc_trace
 660:	aa0003fb 	mov	x27, x0
 664:	b4000ea0 	cbz	x0, 838 <hisi_soc_l3c_do_lock+0x2a8>
 668:	a9005b7a 	stp	x26, x22, [x27]
 66c:	aa0003e2 	mov	x2, x0
 670:	aa1303e1 	mov	x1, x19
 674:	aa1503e0 	mov	x0, x21
 678:	52819803 	mov	w3, #0xcc0                 	// #3264
 67c:	94000000 	bl	0 <xa_store>
			67c: R_AARCH64_CALL26	xa_store
 680:	aa0003f7 	mov	x23, x0
 684:	92400400 	and	x0, x0, #0x3
 688:	9287ff41 	mov	x1, #0xffffffffffffc005    	// #-16379
 68c:	f100081f 	cmp	x0, #0x2
 690:	fa4102e0 	ccmp	x23, x1, #0x0, eq	// eq = none
 694:	54000c88 	b.hi	824 <hisi_soc_l3c_do_lock+0x294>  // b.pmore
 698:	f9421e80 	ldr	x0, [x20, #1080]
 69c:	2a1303f7 	mov	w23, w19
 6a0:	8b160000 	add	x0, x0, x22
 6a4:	f9021e80 	str	x0, [x20, #1080]
 6a8:	37f808b3 	tbnz	w19, #31, 7bc <hisi_soc_l3c_do_lock+0x22c>
 6ac:	f9422e81 	ldr	x1, [x20, #1112]
 6b0:	2a1303e2 	mov	w2, w19
 6b4:	b9442280 	ldr	w0, [x20, #1056]
 6b8:	52800043 	mov	w3, #0x2                   	// #2
 6bc:	97ffff77 	bl	498 <hisi_l3c_lock_ctrl_wait_finished.isra.0>
 6c0:	340008c0 	cbz	w0, 7d8 <hisi_soc_l3c_do_lock+0x248>
 6c4:	531c6e60 	lsl	w0, w19, #4
 6c8:	1114e001 	add	w1, w0, #0x538
 6cc:	8b21c301 	add	x1, x24, w1, sxtw
 6d0:	d50332bf 	dmb	oshst
 6d4:	b900003a 	str	w26, [x1]
 6d8:	1114f001 	add	w1, w0, #0x53c
 6dc:	d360ff5a 	lsr	x26, x26, #32
 6e0:	8b21c301 	add	x1, x24, w1, sxtw
 6e4:	d50332bf 	dmb	oshst
 6e8:	b900003a 	str	w26, [x1]
 6ec:	1114d001 	add	w1, w0, #0x534
 6f0:	8b21c301 	add	x1, x24, w1, sxtw
 6f4:	d50332bf 	dmb	oshst
 6f8:	b9000036 	str	w22, [x1]
 6fc:	91101303 	add	x3, x24, #0x404
 700:	b9400061 	ldr	w1, [x3]
 704:	d50331bf 	dmb	oshld
 708:	2a0103e2 	mov	w2, w1
 70c:	ca020042 	eor	x2, x2, x2
 710:	b5000002 	cbnz	x2, 710 <hisi_soc_l3c_do_lock+0x180>
 714:	d2800022 	mov	x2, #0x1                   	// #1
 718:	9ad32042 	lsl	x2, x2, x19
 71c:	2a020021 	orr	w1, w1, w2
 720:	d50332bf 	dmb	oshst
 724:	b9000061 	str	w1, [x3]
 728:	1114c000 	add	w0, w0, #0x530
 72c:	8b20c300 	add	x0, x24, w0, sxtw
 730:	b9400001 	ldr	w1, [x0]
 734:	d50331bf 	dmb	oshld
 738:	2a0103e2 	mov	w2, w1
 73c:	ca020042 	eor	x2, x2, x2
 740:	b5000002 	cbnz	x2, 740 <hisi_soc_l3c_do_lock+0x1b0>
 744:	121d7821 	and	w1, w1, #0xfffffffb
 748:	32000021 	orr	w1, w1, #0x1
 74c:	d50332bf 	dmb	oshst
 750:	b9000001 	str	w1, [x0]
 754:	f9402bfb 	ldr	x27, [sp, #80]
 758:	52800017 	mov	w23, #0x0                   	// #0
 75c:	b4000079 	cbz	x25, 768 <hisi_soc_l3c_do_lock+0x1d8>
 760:	91109280 	add	x0, x20, #0x424
 764:	089ffc1f 	stlrb	wzr, [x0]
 768:	a94153f3 	ldp	x19, x20, [sp, #16]
 76c:	2a1703e0 	mov	w0, w23
 770:	a9425bf5 	ldp	x21, x22, [sp, #32]
 774:	a94363f7 	ldp	x23, x24, [sp, #48]
 778:	a9446bf9 	ldp	x25, x26, [sp, #64]
 77c:	a8c67bfd 	ldp	x29, x30, [sp], #96
 780:	d50323bf 	autiasp
 784:	d65f03c0 	ret
 788:	91109284 	add	x4, x20, #0x424
 78c:	d2800000 	mov	x0, #0x0                   	// #0
 790:	52800022 	mov	w2, #0x1                   	// #1
 794:	f9800091 	prfm	pstl1strm, [x4]
 798:	885ffc81 	ldaxr	w1, [x4]
 79c:	4a000023 	eor	w3, w1, w0
 7a0:	35000063 	cbnz	w3, 7ac <hisi_soc_l3c_do_lock+0x21c>
 7a4:	88037c82 	stxr	w3, w2, [x4]
 7a8:	35ffff83 	cbnz	w3, 798 <hisi_soc_l3c_do_lock+0x208>
 7ac:	17ffff91 	b	5f0 <hisi_soc_l3c_do_lock+0x60>
 7b0:	f9402bfb 	ldr	x27, [sp, #80]
 7b4:	128001f7 	mov	w23, #0xfffffff0            	// #-16
 7b8:	17ffffe9 	b	75c <hisi_soc_l3c_do_lock+0x1cc>
 7bc:	f9402bfb 	ldr	x27, [sp, #80]
 7c0:	17ffffe7 	b	75c <hisi_soc_l3c_do_lock+0x1cc>
 7c4:	9ac20820 	udiv	x0, x1, x2
 7c8:	9b028400 	msub	x0, x0, x2, x1
 7cc:	b4fff020 	cbz	x0, 5d0 <hisi_soc_l3c_do_lock+0x40>
 7d0:	128002b7 	mov	w23, #0xffffffea            	// #-22
 7d4:	17ffffe5 	b	768 <hisi_soc_l3c_do_lock+0x1d8>
 7d8:	93407e61 	sxtw	x1, w19
 7dc:	aa1503e0 	mov	x0, x21
 7e0:	94000000 	bl	0 <xa_erase>
			7e0: R_AARCH64_CALL26	xa_erase
 7e4:	b4fffe60 	cbz	x0, 7b0 <hisi_soc_l3c_do_lock+0x220>
 7e8:	f9400402 	ldr	x2, [x0, #8]
 7ec:	128001f7 	mov	w23, #0xfffffff0            	// #-16
 7f0:	f9421e81 	ldr	x1, [x20, #1080]
 7f4:	cb020021 	sub	x1, x1, x2
 7f8:	f9021e81 	str	x1, [x20, #1080]
 7fc:	94000000 	bl	0 <kfree>
			7fc: R_AARCH64_CALL26	kfree
 800:	f9402bfb 	ldr	x27, [sp, #80]
 804:	17ffffd6 	b	75c <hisi_soc_l3c_do_lock+0x1cc>
 808:	90000002 	adrp	x2, 0 <cna_queued_spin_lock_slowpath>
			808: R_AARCH64_ADR_PREL_PG_HI21	cna_queued_spin_lock_slowpath
 80c:	aa1903e0 	mov	x0, x25
 810:	f9400042 	ldr	x2, [x2]
			810: R_AARCH64_LDST64_ABS_LO12_NC	cna_queued_spin_lock_slowpath
 814:	d63f0040 	blr	x2
 818:	17ffff77 	b	5f4 <hisi_soc_l3c_do_lock+0x64>
 81c:	128002b7 	mov	w23, #0xffffffea            	// #-22
 820:	17ffffcf 	b	75c <hisi_soc_l3c_do_lock+0x1cc>
 824:	aa1b03e0 	mov	x0, x27
 828:	d34286f7 	ubfx	x23, x23, #2, #32
 82c:	94000000 	bl	0 <kfree>
			82c: R_AARCH64_CALL26	kfree
 830:	f9402bfb 	ldr	x27, [sp, #80]
 834:	17ffffca 	b	75c <hisi_soc_l3c_do_lock+0x1cc>
 838:	f9402bfb 	ldr	x27, [sp, #80]
 83c:	12800177 	mov	w23, #0xfffffff4            	// #-12
 840:	17ffffc7 	b	75c <hisi_soc_l3c_do_lock+0x1cc>

Disassembly of section .init.text:

Disassembly of section .exit.text:

Disassembly of section .plt:

Disassembly of section .text.ftrace_trampoline:

---


Linux localhost.localdomain 6.6.0-159.4.13.167.oe2403sp4.aarch64 #1 SMP Mon Sep  7 19:43:02 CST 2026 aarch64 aarch64 aarch64 GNU/Linux
filename:       /lib/modules/6.6.0-159.4.13.167.oe2403sp4.aarch64/kernel/drivers/soc/hisilicon/hisi_soc_l3c.ko.xz
license:        GPL
author:         Yushan Wang <wangyushan12@huawei.com>
description:    Driver supporting cache lockdown for Hisilicon L3 cache
srcversion:     73DC26D554B9B5EDD84CDE3
alias:          acpi*:HISI0501:*
depends:        
intree:         Y
name:           hisi_soc_l3c
vermagic:       6.6.0-159.4.13.167.oe2403sp4.aarch64 SMP mod_unload modversions aarch64
sig_id:         PKCS#7
signer:         openEuler kernel ICA 1
sig_key:        C2:64:6F:AD:36:99:D1:DA:28:A3:2C:91:23:B8:B4:5D
sig_hashalgo:   sha256
signature:      45:D1:FE:AB:2C:6F:D1:65:9C:C3:32:CA:B2:B7:5E:D7:A0:05:FE:7B:
		
