/*
 * imu_live_app: live gesture classification on the data_live design (two DFX slots).
 *
 *   IMU (SPI) -> filter slot filt_0 (raw | fir | iir) -> BRAM ring (512 frames + 256 mirror)
 *             -> NN slot hier_0 (6 CNN/SNN variants) reads the newest 256-frame window.
 *
 * The PC (py_code/fpga_live.py) loads the two partial bitstreams, starts the live loop and
 * prints what comes back. The PS polls frame_count (GPIO) and runs the kernel every HOP frames
 * on the newest window; every result goes to the PC, and a gesture event is sent when the same
 * non-idle class wins 3 windows in a row (then nothing for REFRACTORY frames).
 *
 * Hardware (block design data_live, project vivado_live):
 *   BRAM          0x4000_0000  word 6*f+c, ring frame f, axis c (Gx Gy Gz Ax Ay Az), int16 in low bits
 *                              newest window start = (frame_count - 256) mod 512, byte addr = BRAM + 24*start
 *   GPIO          0x4120_0000  ch1 (0x0) = frame_count (complete frames since ring reset)
 *                              ch2 (0x8) = swap bit: 1 = ring + filter held in reset
 *   kernel CTRL   0x43C0_0000  same register map for all six NN variants
 *   NN decoupler  0x43C2_0000  register 0: 1 = decouple
 *
 * Filter swap: swap = 1 -> PCAP filter partial -> swap = 0. The ring re-aligns on the next frame and
 * frame_count restarts at 0; the first window is ready at frame_count = 256 (about 2.5 s).
 *
 * UART: banner at 115200, then BAUD, binary, little endian. Commands / replies:
 *   'P'                                  -> 'p' "LIV1" u32 timer_hz u32 frame_count
 *   'L' u8 slot u32 nbytes u32 bytesum <bytes>
 *        slot 0 = filter, 1 = NN         -> 'l' u32 status u32 load_ticks
 *   'S' u8 model_id u16 hop              -> 's' u32 status, then a stream of
 *        'w' u32 seq u32 frame_end u32 pred i32 logits[5] u32 infer_ticks u32 total_ticks
 *            u16 skipped u8 model                                         (one per window, 40 bytes)
 *        'g' u32 gseq u32 frame_end u8 model u8 gesture                   (gesture event, 11 bytes)
 *        until the PC sends 'X'          -> 'x' u32 windows u32 skipped_total
 *   frame_end   = frame_count at the end of the window (the timestamp, in IMU frames).
 *   infer_ticks = kernel start .. ap_done; total_ticks = new frame seen .. result ready (before UART).
 *   skipped     = hops dropped since the last window because the PS fell behind (should stay 0).
 */

#include "xparameters.h"
#include "xil_io.h"
#include "xil_cache.h"
#include "xil_printf.h"
#include "xuartps.h"
#include "xdevcfg.h"
#include "sleep.h"

/* ---------------------------------------------------------------- configuration */
#define BAUD          921600U    /* must match BAUD in py_code/fpga_live.py */

#define BRAM_BASE     0x40000000U
#define GPIO_BASE     0x41200000U
#define GPIO_FC       (GPIO_BASE + 0x0U)   /* channel 1 data: frame_count */
#define GPIO_SWAP     (GPIO_BASE + 0x8U)   /* channel 2 data: swap bit    */
#define NN_BASE       0x43C00000U
#define DEC_BASE      0x43C20000U
#define UART_BASE     XPAR_XUARTPS_0_BASEADDR
#define DCFG_BASE     XPAR_XDEVCFG_0_BASEADDR

#define AP_CTRL       0x00U
#define WINDOW_LO     0x10U
#define WINDOW_HI     0x14U
#define PRED          0x1cU
#define LOGITS        0x40U

#define AXES          6U
#define WIN           256U
#define RING          512U
#define N_CLASSES     5U
#define IDLE_CLASS    4U          /* circle 0, square 1, triangle 2, stroke 3, idle 4 */
#define CONFIRM       3U          /* same non-idle class this many windows in a row */
#define REFRACTORY    104U        /* frames (~1 s) without a new gesture after an event */

#define PBUF_BYTES    (1536U * 1024U)

#define ST_OK         0U
#define ST_CHECKSUM   1U
#define ST_TOO_BIG    2U
#define ST_NO_SYNC    3U
#define ST_PCAP       4U
#define ST_TIMEOUT    5U
#define ST_BAD_ARGS   6U

#define SLCR_LOCK          0xF8000004U
#define SLCR_UNLOCK        0xF8000008U
#define SLCR_PCAP_CLK_CTRL 0xF8000168U
#define SLCR_LOCK_VAL      0x767BU
#define SLCR_UNLOCK_VAL    0xDF0DU
#define SYNC_WORD          0xAA995566U

#define TIMER_HZ      ((u32)(XPAR_CPU_CORE_CLOCK_FREQ_HZ / 2U))
#define GTIMER_BASE   0xF8F00200U

static u32 pbuf[PBUF_BYTES / 4U] __attribute__((aligned(64)));
static XUartPs uart;
static XDcfg dcfg;

static u32 now(void) { return Xil_In32(GTIMER_BASE + 0x0U); }

/* frame_count comes from the 1.9 MHz IMU clock domain without a synchronizer:
   read until two reads agree, so a value caught while it changes is never used. */
static u32 frame_count(void)
{
    u32 a = Xil_In32(GPIO_FC), b;
    while ((b = Xil_In32(GPIO_FC)) != a) a = b;
    return a;
}

/* ---------------------------------------------------------------- UART helpers (polled) */
static int rx_lost;
static u8 rx8(void)
{
    if (rx_lost) return 0;
    u32 t0 = now();
    while (!XUartPs_IsReceiveData(UART_BASE)) {
        if ((u32)(now() - t0) > TIMER_HZ / 2U) { rx_lost = 1; return 0; }
    }
    return XUartPs_RecvByte(UART_BASE);
}
static u16 rx16(void)   { u16 v = rx8(); v |= (u16)rx8() << 8; return v; }
static u32 rx32(void)   { u32 v = rx16(); v |= (u32)rx16() << 16; return v; }
static void tx8(u8 v)   { XUartPs_SendByte(UART_BASE, v); }
static void tx16(u16 v) { tx8((u8)v); tx8((u8)(v >> 8)); }
static void tx32(u32 v) { tx16((u16)v); tx16((u16)(v >> 16)); }

/* ---------------------------------------------------------------- partial reconfiguration */
/* slot 0 (filter): the ring and the filter are held in reset (swap = 1) while the partial loads,
   so whatever the slot outputs during the load is ignored; no decoupler needed.
   slot 1 (NN): the AXI decoupler isolates the kernel ports during the load. */
static u32 pcap_load(u32 slot, u32 nwords, u32 *ticks)
{
    u32 i, sync = 0;
    for (i = 0; i < 64U && i < nwords; i++) {
        if (pbuf[i] == SYNC_WORD) { sync = 1; break; }
        if (pbuf[i] == 0x665599AAU) { sync = 2; break; }
    }
    if (sync == 0) return ST_NO_SYNC;
    if (sync == 2) for (i = 0; i < nwords; i++) pbuf[i] = __builtin_bswap32(pbuf[i]);
    Xil_DCacheFlushRange((UINTPTR)pbuf, nwords * 4U);

    u32 t0 = now();
    if (slot == 0U) Xil_Out32(GPIO_SWAP, 1U);
    else            Xil_Out32(DEC_BASE, 1U);

    u32 clk = Xil_In32(SLCR_PCAP_CLK_CTRL);
    if (!(clk & 1U)) {
        Xil_Out32(SLCR_UNLOCK, SLCR_UNLOCK_VAL);
        Xil_Out32(SLCR_PCAP_CLK_CTRL, clk | 1U);
        Xil_Out32(SLCR_LOCK, SLCR_LOCK_VAL);
    }
    XDcfg_EnablePCAP(&dcfg);
    XDcfg_SetControlRegister(&dcfg, XDCFG_CTRL_PCAP_PR_MASK);
    XDcfg_IntrClear(&dcfg, XDCFG_IXR_ALL_MASK);

    u32 st = ST_OK;
    if (XDcfg_Transfer(&dcfg, (u8 *)pbuf, nwords, (u8 *)XDCFG_DMA_INVALID_ADDRESS, 0,
                       XDCFG_NON_SECURE_PCAP_WRITE) != XST_SUCCESS) {
        st = ST_PCAP;
    } else {
        u32 need = XDCFG_IXR_DMA_DONE_MASK | XDCFG_IXR_D_P_DONE_MASK, irq;
        u32 tstart = now();
        do {
            irq = XDcfg_IntrGetStatus(&dcfg);
            if (irq & XDCFG_IXR_ERROR_FLAGS_MASK) { st = ST_PCAP; break; }
            if ((u32)(now() - tstart) > TIMER_HZ) { st = ST_TIMEOUT; break; }
        } while ((irq & need) != need);
    }

    if (slot == 0U) {
        usleep(100);                 /* >= 16 clk_div cycles (8.4 us) so swap_rst sees the reset */
        Xil_Out32(GPIO_SWAP, 0U);    /* ring re-aligns on the next frame, frame_count restarts at 0 */
    } else {
        Xil_Out32(DEC_BASE, 0U);
    }
    *ticks = now() - t0;
    return st;
}

static void cmd_load(void)
{
    u32 slot = rx8(), nbytes = rx32(), sum = rx32(), got = 0, i;
    u8 *p = (u8 *)pbuf;
    u32 st = ST_OK, ticks = 0;

    if (nbytes > PBUF_BYTES || (nbytes & 3U) || slot > 1U) {
        for (i = 0; i < nbytes && i < 4U * PBUF_BYTES; i++) (void)rx8();
        if (rx_lost) return;
        st = (slot > 1U) ? ST_BAD_ARGS : ST_TOO_BIG;
    } else {
        for (i = 0; i < nbytes; i++) { p[i] = rx8(); got += p[i]; }
        if (rx_lost) return;
        st = (got == sum) ? pcap_load(slot, nbytes / 4U, &ticks) : ST_CHECKSUM;
    }
    tx8('l'); tx32(st); tx32(ticks);
}

/* ---------------------------------------------------------------- inference */
static u32 run_window(u32 frame_end, u32 *pred, s32 logits[N_CLASSES], u32 *ticks)
{
    u32 start = (frame_end - WIN) % RING, c;
    Xil_Out32(NN_BASE + WINDOW_LO, BRAM_BASE + start * AXES * 4U);
    Xil_Out32(NN_BASE + WINDOW_HI, 0U);

    u32 t0 = now();
    Xil_Out32(NN_BASE + AP_CTRL, 1U);
    while (!(Xil_In32(NN_BASE + AP_CTRL) & 2U)) {
        if ((u32)(now() - t0) > TIMER_HZ) { *ticks = 0; return ST_TIMEOUT; }
    }
    *ticks = now() - t0;
    *pred = Xil_In32(NN_BASE + PRED);
    for (c = 0; c < N_CLASSES; c++) logits[c] = (s32)Xil_In32(NN_BASE + LOGITS + 4U * c);
    return ST_OK;
}

/* live loop: runs until the PC sends 'X' */
static void cmd_start(void)
{
    u32 model = rx8(), hop = rx16();
    if (rx_lost) return;
    if (hop == 0U || hop > RING - WIN) { tx8('s'); tx32(ST_BAD_ARGS); return; }
    tx8('s'); tx32(ST_OK);

    u32 seq = 0, gseq = 0, skipped_total = 0;
    u32 run_class = 0xFFFFFFFFU, run_len = 0;
    u32 last_event = 0, have_event = 0;
    u32 fc = frame_count();
    /* next window end: first one at WIN, then every hop (grid WIN + k*hop) */
    u32 target = (fc < WIN) ? WIN : WIN + ((fc - WIN) / hop) * hop + hop;

    for (;;) {
        if (XUartPs_IsReceiveData(UART_BASE) && XUartPs_RecvByte(UART_BASE) == 'X') break;

        fc = frame_count();
        if (fc + RING < target) {           /* frame_count restarted (ring reset): start over */
            target = WIN; run_len = 0; have_event = 0;
            continue;
        }
        if (fc < target) continue;

        u32 t_detect = now();
        u32 skipped = 0;
        while (fc >= target + hop) { target += hop; skipped++; }   /* PS fell behind: newest window */
        skipped_total += skipped;

        u32 pred = 0xFFFFFFFFU, infer = 0, c;
        s32 lg[N_CLASSES] = {0};
        if (run_window(target, &pred, lg, &infer) != ST_OK) pred = 0xFFFFFFFFU;
        u32 total = now() - t_detect;

        tx8('w'); tx32(seq); tx32(target); tx32(pred);
        for (c = 0; c < N_CLASSES; c++) tx32((u32)lg[c]);
        tx32(infer); tx32(total); tx16((u16)skipped); tx8((u8)model);

        /* gesture decision: CONFIRM equal non-idle windows in a row, then REFRACTORY frames quiet */
        if (pred == run_class) run_len++; else { run_class = pred; run_len = 1; }
        if (pred < IDLE_CLASS && run_len == CONFIRM &&
            (!have_event || target - last_event >= REFRACTORY)) {
            tx8('g'); tx32(gseq++); tx32(target); tx8((u8)model); tx8((u8)pred);
            last_event = target; have_event = 1;
        }
        seq++;
        target += hop;
    }
    tx8('x'); tx32(seq); tx32(skipped_total);
}

/* ---------------------------------------------------------------- main */
int main(void)
{
    XUartPs_Config *uc = XUartPs_LookupConfig(UART_BASE);
    XUartPs_CfgInitialize(&uart, uc, uc->BaseAddress);
    XDcfg_Config *dc = XDcfg_LookupConfig(DCFG_BASE);
    XDcfg_CfgInitialize(&dcfg, dc, dc->BaseAddr);

    Xil_Out32(DEC_BASE, 0U);
    Xil_Out32(GPIO_SWAP, 0U);
    Xil_Out32(GTIMER_BASE + 0x8U, Xil_In32(GTIMER_BASE + 0x8U) | 1U);

    xil_printf("\r\nimu_live_app: live classification. frame_count=%d. Switching UART to %d baud, run py_code/fpga_live.py\r\n",
               (int)frame_count(), BAUD);
    while (!(XUartPs_ReadReg(UART_BASE, XUARTPS_SR_OFFSET) & XUARTPS_SR_TXEMPTY)) { }
    usleep(2000);
    XUartPs_SetBaudRate(&uart, BAUD);

    for (;;) {
        rx_lost = 0;
        switch (XUartPs_RecvByte(UART_BASE)) {
        case 'P': tx8('p'); tx32(0x3156494CU); tx32(TIMER_HZ); tx32(frame_count()); break;   /* "LIV1" */
        case 'L': cmd_load();  break;
        case 'S': cmd_start(); break;
        default:  break;
        }
    }
    return 0;
}
