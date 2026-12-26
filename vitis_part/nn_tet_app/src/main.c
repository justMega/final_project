/*
 * nn_tet_app: hardware test of the six DFX network variants (data_test_raw design).
 *
 * The PC (py_code/fpga_test.py) drives everything over the USB-UART:
 *   1. it sends a partial bitstream (vivado_part/bitstreams/<variant>.bin),
 *      the PS loads it into the slot hier_0 through PCAP (decoupler on during the load);
 *   2. it sends whole recordings (416 frames x 6 axes, int16); the PS writes them into
 *      the BRAM and runs the kernel on every window (256 frames, hop 26 -> 7 windows).
 *      The kernel reads the window straight from the BRAM (pointer = BRAM + start frame),
 *      so nothing is copied. Each run is timed with the Cortex-A9 global timer (TIMER_HZ = CPU clock / 2).
 *
 * Hardware (block design data_test_raw):
 *   BRAM            0x4000_0000  32 KB, word 6*k+c = axis c of frame k (int16 in the low bits)
 *   kernel CTRL     0x43C0_0000  same register map for all six variants (imu_cnn / imu_snn ...)
 *   DFX decoupler   0x43C2_0000  register 0: 1 = decouple, 0 = couple
 *
 * UART: the app prints one banner line at 115200 baud, then switches to BAUD (binary protocol).
 * All numbers are little endian. Commands from the PC, replies from the PS:
 *
 *   'P'                                           -> 'p' u32 magic "NTT1", u32 timer ticks per second,
 *                                                    u32 max frames per recording
 *   'L' u32 nbytes u32 bytesum <nbytes>           -> 'l' u32 status, u32 load ticks, u32 AP_CTRL after load
 *   'R' u16 nframes u16 hop u32 bytesum <nframes*6 int16>
 *                                                 -> 'r' u32 status, u16 nwin,
 *                                                    nwin x { u32 pred, i32 logits[5], u32 ticks }
 *   bytesum = sum of all payload bytes (mod 2^32), checks the UART transfer.
 *   logits are ap_fixed<32,16>: value = raw / 65536.
 */

#include "xparameters.h"
#include "xil_io.h"
#include "xil_cache.h"
#include "xil_printf.h"
#include "xuartps.h"
#include "xdevcfg.h"
#include "sleep.h"

/* ---------------------------------------------------------------- configuration */
#define BAUD          921600U    /* must match BAUD in py_code/fpga_test.py */

#define BRAM_BASE     XPAR_AXI_BRAM_CTRL_0_BASEADDR      /* 0x4000_0000, seen the same by PS and kernel */
#define BRAM_WORDS    (32768U / 4U)
#define NN_BASE       0x43C00000U                          /* kernel s_axi_CTRL (every variant) */
#define DEC_BASE      0x43C20000U                          /* dfx_decoupler_0 s_axi_reg */
#define UART_BASE     XPAR_XUARTPS_0_BASEADDR
#define DCFG_BASE     XPAR_XDEVCFG_0_BASEADDR

/* HLS register map (identical for imu_cnn, imu_snn and the fir/iir copies) */
#define AP_CTRL       0x00U   /* bit0 ap_start, bit1 ap_done (clear on read), bit2 ap_idle */
#define WINDOW_LO     0x10U
#define WINDOW_HI     0x14U
#define PRED          0x1cU
#define LOGITS        0x40U   /* 5 x 32 bit */

#define AXES          6U
#define WIN           256U
#define N_CLASSES     5U
#define MAX_FRAMES    (BRAM_WORDS / AXES)     /* 1365 frames fit in the BRAM */

#define PBUF_BYTES    (1536U * 1024U)         /* partial bitstreams are ~975 KB */

/* status codes (also in fpga_test.py) */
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

#define SYNC_WORD     0xAA995566U

/* Zynq global timer (XTime) ticks at half the CPU clock: 325 MHz on the PYNQ-Z2 (650 MHz CPU) */
#define TIMER_HZ      ((u32)(XPAR_CPU_CORE_CLOCK_FREQ_HZ / 2U))

static u32 pbuf[PBUF_BYTES / 4U] __attribute__((aligned(64)));   /* partial bitstream, in DDR */
static XUartPs uart;
static XDcfg dcfg;

/* Cortex-A9 global timer (the counter XTime also uses), read directly: 64-bit, low word is enough
   for intervals < 13 s (unsigned subtraction handles the wrap). */
#define GTIMER_BASE   0xF8F00200U
static u32 now(void)           { return Xil_In32(GTIMER_BASE + 0x0U); }

/* ---------------------------------------------------------------- UART helpers (polled) */
/* Inside a command, a gap of more than 0.5 s means the PC stopped sending (script interrupted):
   rx_lost is set, the remaining reads return 0 at once and the command is dropped without a reply,
   so the next command from a new script run is understood again. */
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
static u16 rx16(void)          { u16 v = rx8(); v |= (u16)rx8() << 8; return v; }
static u32 rx32(void)          { u32 v = rx16(); v |= (u32)rx16() << 16; return v; }
static void tx8(u8 v)          { XUartPs_SendByte(UART_BASE, v); }
static void tx16(u16 v)        { tx8((u8)v); tx8((u8)(v >> 8)); }
static void tx32(u32 v)        { tx16((u16)v); tx16((u16)(v >> 16)); }

/* ---------------------------------------------------------------- partial reconfiguration */
static u32 pcap_load(u32 nwords, u32 *ticks)
{
    /* The PCAP wants each 32-bit word with the sync word reading 0xAA995566.
       write_bitstream -bin_file stores the bytes AA 99 55 66, which a little-endian
       ARM reads as 0x665599AA -> swap every word. Accept both orders. */
    u32 i, sync = 0;
    for (i = 0; i < 64U && i < nwords; i++) {
        if (pbuf[i] == SYNC_WORD) { sync = 1; break; }
        if (pbuf[i] == 0x665599AAU) { sync = 2; break; }
    }
    if (sync == 0) return ST_NO_SYNC;
    if (sync == 2) for (i = 0; i < nwords; i++) pbuf[i] = __builtin_bswap32(pbuf[i]);
    Xil_DCacheFlushRange((UINTPTR)pbuf, nwords * 4U);     /* the PCAP DMA reads DDR, not the cache */

    u32 t0 = now();
    Xil_Out32(DEC_BASE, 1U);                              /* decouple: kernel AXI ports held quiet */

    u32 clk = Xil_In32(SLCR_PCAP_CLK_CTRL);               /* PCAP clock on (normally on already) */
    if (!(clk & 1U)) {
        Xil_Out32(SLCR_UNLOCK, SLCR_UNLOCK_VAL);
        Xil_Out32(SLCR_PCAP_CLK_CTRL, clk | 1U);
        Xil_Out32(SLCR_LOCK, SLCR_LOCK_VAL);
    }
    XDcfg_EnablePCAP(&dcfg);
    XDcfg_SetControlRegister(&dcfg, XDCFG_CTRL_PCAP_PR_MASK);   /* partial: no PL reset */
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
            if ((u32)(now() - tstart) > TIMER_HZ) { st = ST_TIMEOUT; break; }  /* 1 s */
        } while ((irq & need) != need);
    }

    Xil_Out32(DEC_BASE, 0U);                              /* couple again */
    *ticks = now() - t0;
    return st;
}

static void cmd_load(void)
{
    u32 nbytes = rx32(), sum = rx32(), got = 0, i;
    u8 *p = (u8 *)pbuf;
    u32 st = ST_OK, ticks = 0;

    if (nbytes > PBUF_BYTES || (nbytes & 3U)) {           /* still read the bytes, to stay in step */
        for (i = 0; i < nbytes; i++) (void)rx8();
        if (rx_lost) return;
        st = ST_TOO_BIG;
    } else {
        for (i = 0; i < nbytes; i++) { p[i] = rx8(); got += p[i]; }
        if (rx_lost) return;                              /* PC stopped sending: drop the command */
        st = (got == sum) ? pcap_load(nbytes / 4U, &ticks) : ST_CHECKSUM;
    }
    tx8('l'); tx32(st); tx32(ticks); tx32(Xil_In32(NN_BASE + AP_CTRL));
}

/* ---------------------------------------------------------------- inference */
static u32 run_window(u32 start_frame, u32 *pred, s32 logits[N_CLASSES], u32 *ticks)
{
    u32 addr = BRAM_BASE + start_frame * AXES * 4U, c;
    Xil_Out32(NN_BASE + WINDOW_LO, addr);
    Xil_Out32(NN_BASE + WINDOW_HI, 0U);

    u32 t0 = now();
    Xil_Out32(NN_BASE + AP_CTRL, 1U);                     /* ap_start */
    while (!(Xil_In32(NN_BASE + AP_CTRL) & 2U)) {         /* ap_done */
        if ((u32)(now() - t0) > TIMER_HZ) { *ticks = 0; return ST_TIMEOUT; }
    }
    *ticks = now() - t0;

    *pred = Xil_In32(NN_BASE + PRED);
    for (c = 0; c < N_CLASSES; c++) logits[c] = (s32)Xil_In32(NN_BASE + LOGITS + 4U * c);
    return ST_OK;
}

static void cmd_run(void)
{
    u32 nframes = rx16(), hop = rx16(), sum = rx32(), got = 0, i;
    u32 nvals = nframes * AXES;
    u32 st = ST_OK;

    if (nframes > MAX_FRAMES || nframes < WIN || hop == 0U) st = ST_BAD_ARGS;
    for (i = 0; i < nvals; i++) {
        u8 lo = rx8(), hi = rx8();
        got += (u32)lo + (u32)hi;
        if (st == ST_OK) {
            s16 v = (s16)((u16)lo | ((u16)hi << 8));
            Xil_Out32(BRAM_BASE + 4U * i, (u32)(s32)v);      /* sign-extended, kernel uses the low 16 bits */
        }
    }
    if (rx_lost) return;                                  /* PC stopped sending: drop the command */
    if (st == ST_OK && got != sum) st = ST_CHECKSUM;

    u32 nwin = (st == ST_OK) ? (nframes - WIN) / hop + 1U : 0U;
    tx8('r'); tx32(st); tx16((u16)nwin);
    for (i = 0; i < nwin; i++) {
        u32 pred = 0xFFFFFFFFU, ticks = 0, c;
        s32 lg[N_CLASSES] = {0};
        if (run_window(i * hop, &pred, lg, &ticks) != ST_OK) pred = 0xFFFFFFFFU;
        tx32(pred);
        for (c = 0; c < N_CLASSES; c++) tx32((u32)lg[c]);
        tx32(ticks);
    }
}

/* ---------------------------------------------------------------- main */
int main(void)
{
    XUartPs_Config *uc = XUartPs_LookupConfig(UART_BASE);
    XUartPs_CfgInitialize(&uart, uc, uc->BaseAddress);
    XDcfg_Config *dc = XDcfg_LookupConfig(DCFG_BASE);
    XDcfg_CfgInitialize(&dcfg, dc, dc->BaseAddr);

    Xil_Out32(DEC_BASE, 0U);                              /* make sure the slot is coupled */
    Xil_Out32(GTIMER_BASE + 0x8U, Xil_In32(GTIMER_BASE + 0x8U) | 1U);   /* global timer running */

    xil_printf("\r\nnn_tet_app: DFX network test. Switching UART to %d baud, run py_code/fpga_test.py\r\n", BAUD);
    while (!(XUartPs_ReadReg(UART_BASE, XUARTPS_SR_OFFSET) & XUARTPS_SR_TXEMPTY)) { }  /* let the banner leave first */
    usleep(2000);                                         /* ... including the last byte in the shifter */
    XUartPs_SetBaudRate(&uart, BAUD);

    for (;;) {
        rx_lost = 0;
        switch (XUartPs_RecvByte(UART_BASE)) {            /* wait for the next command, no timeout */
        case 'P':
            tx8('p'); tx32(0x3154544EU); tx32(TIMER_HZ); tx32(MAX_FRAMES);
            break;
        case 'L': cmd_load(); break;
        case 'R': cmd_run();  break;
        default:  break;                                  /* ignore anything else (line noise) */
        }
    }
    return 0;
}
