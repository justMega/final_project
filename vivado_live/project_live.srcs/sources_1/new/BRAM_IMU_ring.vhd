----------------------------------------------------------------------------------
-- Module Name: BRAM_IMU_ring - Behavioral
--
-- LIVE mode replacement for BRAM_IMU_con2: writes the IMU stream into BRAM
-- continuously as a ring buffer, so the PS can classify the newest 256 frames
-- at any moment (sliding window, hop 26 frames).
--
-- Layout (word = 32 bits, low 16 bits = signed sample, same as BRAM_IMU_con2):
--   ring  : frames 0 .. RING-1        word 6*f + c   (c = Gx Gy Gz Ax Ay Az)
--   mirror: frames RING .. RING+255   = copy of frames 0 .. 255
--   Every sample of ring frames 0..255 is written TWICE (at f and f+RING).
--   Then ANY 256-frame window starting at ring frame p (0..RING-1) lies in one
--   straight address range [p, p+255], so the HLS kernel never has to wrap.
--   RING = 512 frames -> (512 + 256) * 6 = 4608 words = 18432 bytes (< 32K range).
--
-- frame_count: number of COMPLETE frames written since reset (free running,
--   32 bit). Connect to an AXI GPIO input. The newest complete window is
--     start = (frame_count - 256) mod RING,   byte address = BRAM_BASE + 24*start
--   valid once frame_count >= 256.
--   While the PS reads that window, new frames go to ring frame frame_count mod RING,
--   which is 256 frames (~2.5 s) away from the window, so the window is never
--   overwritten during inference.
--
-- Assumes new_data pulses are at least 2 clocks apart (they are ~1.6 ms apart),
-- because the mirror copy is written on the clock after the normal write.
----------------------------------------------------------------------------------

library IEEE;
use IEEE.STD_LOGIC_1164.ALL;
use IEEE.NUMERIC_STD.ALL;

entity BRAM_IMU_ring is
    port (
        clk          : in  std_logic;
        rst          : in  std_logic;
        data_in      : in  std_logic_vector(15 downto 0);
        new_data     : in  std_logic;
        addres_count : in  std_logic_vector(3 downto 0);   -- from CTRL, used for frame alignment

        bram_dout    : out std_logic_vector(31 downto 0);
        bram_addr    : out std_logic_vector(31 downto 0);
        bram_we      : out std_logic_vector(3 downto 0);
        bram_en      : out std_logic;
        frame_count  : out std_logic_vector(31 downto 0)
    );
end BRAM_IMU_ring;

architecture Behavioral of BRAM_IMU_ring is
    constant RING_WORDS   : unsigned(12 downto 0) := to_unsigned(512 * 6, 13);  -- 3072
    constant MIRROR_WORDS : unsigned(12 downto 0) := to_unsigned(256 * 6, 13);  -- 1536

    signal waddr       : unsigned(12 downto 0) := (others => '0');  -- word address in ring, 0..3071
    signal axis        : unsigned(2 downto 0)  := (others => '0');  -- 0..5 inside the frame
    signal frames      : unsigned(31 downto 0) := (others => '0');
    signal active      : std_logic := '0';                          -- aligned to a frame boundary
    signal mirror_pend : std_logic := '0';
    signal mirror_addr : unsigned(12 downto 0) := (others => '0');
    signal mirror_data : std_logic_vector(15 downto 0) := (others => '0');
begin
    process(clk)
    begin
        if rising_edge(clk) then
            if rst = '1' then
                waddr       <= (others => '0');
                axis        <= (others => '0');
                frames      <= (others => '0');
                active      <= '0';
                mirror_pend <= '0';
                bram_we     <= "0000";
                bram_dout   <= (others => '0');
                bram_addr   <= (others => '0');
            else
                bram_we <= "0000";

                -- start only on a frame boundary (same rule as BRAM_IMU_con2):
                -- CTRL is reading Gx_L (ROM index 1), so the next word is Gx
                if active = '0' and addres_count = "0001" then
                    active <= '1';
                    waddr  <= (others => '0');
                    axis   <= (others => '0');
                end if;

                if mirror_pend = '1' then
                    -- second write: copy of a ring frame 0..255 into the mirror area
                    bram_addr   <= (31 downto 15 => '0') & std_logic_vector(mirror_addr) & "00";
                    bram_dout   <= x"0000" & mirror_data;
                    bram_we     <= "1111";
                    mirror_pend <= '0';

                elsif new_data = '1' and active = '1' then
                    -- normal write into the ring
                    bram_addr <= (31 downto 15 => '0') & std_logic_vector(waddr) & "00";
                    bram_dout <= x"0000" & data_in;
                    bram_we   <= "1111";

                    if waddr < MIRROR_WORDS then
                        mirror_pend <= '1';
                        mirror_addr <= waddr + RING_WORDS;
                        mirror_data <= data_in;
                    end if;

                    if waddr = RING_WORDS - 1 then
                        waddr <= (others => '0');
                    else
                        waddr <= waddr + 1;
                    end if;

                    if axis = 5 then             -- Az written: frame complete
                        axis   <= (others => '0');
                        frames <= frames + 1;
                    else
                        axis <= axis + 1;
                    end if;
                end if;
            end if;
        end if;
    end process;

    frame_count <= std_logic_vector(frames);
    bram_en     <= '1';
end Behavioral;
