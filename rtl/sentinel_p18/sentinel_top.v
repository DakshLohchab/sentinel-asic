// Synthesizable top-level wrapper skeleton for SENTINEL Phase 1.8 ASIC (IHP SG13G2 130 nm)
// Integrates:
//   - Multiplier-free G4b_fixed activity gate (g4b_hp_env)
//   - Opt2a dual-MAC + Q31 dyadic requantizer (mac_pe_2x)
//   - 3 x RM_IHPSG13_1P_8192x32_c4 SRAM macro port interfaces (32 KiB each = 96 KiB total)
//   - Power-aware wake scheduler FSM: SLEEP -> COLD_START -> WARM_STEP -> VERIFY -> WAKE_IRQ
`timescale 1ns/1ps

module sentinel_top (
    input  wire        clk,
    input  wire        rst_n,
    // 16-bit signed PCM stream @ 16 kHz
    input  wire        pcm_valid,
    input  wire signed [15:0] pcm_in,
    // Runtime configuration thresholds (from CSR / strap)
    input  wire [23:0] gate_floor_q24,
    input  wire [23:0] gate_margin_q24,
    input  wire signed [31:0] wake_thresh_acc,
    // 3 x IHP SG13G2 8192x32 1P SRAM bank interfaces (port names match RM_IHPSG13_1P_8192x32_c4)
    output wire        sram0_men,
    output wire        sram0_wen,
    output wire        sram0_ren,
    output wire [12:0] sram0_addr,
    output wire [31:0] sram0_din,
    input  wire [31:0] sram0_dout,
    output wire        sram1_men,
    output wire        sram1_wen,
    output wire        sram1_ren,
    output wire [12:0] sram1_addr,
    output wire [31:0] sram1_din,
    input  wire [31:0] sram1_dout,
    output wire        sram2_men,
    output wire        sram2_wen,
    output wire        sram2_ren,
    output wire [12:0] sram2_addr,
    output wire [31:0] sram2_din,
    input  wire [31:0] sram2_dout,
    // Outputs
    output wire        gate_live,
    output reg  [2:0]  fsm_state,
    output reg         wake_irq
);
    localparam [2:0] ST_SLEEP      = 3'd0;
    localparam [2:0] ST_COLD_START = 3'd1;
    localparam [2:0] ST_WARM_STEP  = 3'd2;
    localparam [2:0] ST_VERIFY     = 3'd3;
    localparam [2:0] ST_WAKE_IRQ   = 3'd4;

    wire        frame_valid;
    wire [23:0] frame_env;
    wire        cold_start_pulse;
    wire [7:0]  hang_timer;
    wire [1:0]  high_streak;

    g4b_hp_env u_gate (
        .clk               (clk),
        .rst_n             (rst_n),
        .sample_valid      (pcm_valid),
        .sample_in         (pcm_in),
        .thresh_floor_q24  (gate_floor_q24),
        .thresh_margin_q24 (gate_margin_q24),
        .frame_valid       (frame_valid),
        .frame_env         (frame_env),
        .live_out          (gate_live),
        .cold_start_pulse  (cold_start_pulse),
        .hang_timer        (hang_timer),
        .high_streak       (high_streak)
    );

    // Dual-MAC PE (active only outside ST_SLEEP to save dynamic power!).
    wire signed [31:0] mac_acc_out;
    wire               req_valid;
    wire signed [9:0]  req_out;
    wire               pe_active = (fsm_state == ST_COLD_START) ||
                                   (fsm_state == ST_WARM_STEP)  ||
                                   (fsm_state == ST_VERIFY);

    mac_pe_2x u_pe (
        .clk              (clk),
        .rst_n            (rst_n),
        .mac_en           (pe_active & sram0_ren),
        .acc_clear        (cold_start_pulse),
        .acc_load_bias    (1'b0),
        .act_is_unsigned  (1'b1),
        .bias_in          (32'sd0),
        .act0             (sram2_dout[7:0]),
        .act1             (sram2_dout[15:8]),
        .w0               ($signed(sram1_dout[7:0])),
        .w1               ($signed(sram1_dout[15:8])),
        .acc_out          (mac_acc_out),
        .req_en           (1'b0),
        .req_acc_in       (mac_acc_out),
        .req_m            (32'sd0),
        .req_shift        (5'd0),
        .req_unsigned_out (1'b1),
        .req_valid        (req_valid),
        .req_out          (req_out)
    );

    // SRAM bank interface placeholders (power-gated when ST_SLEEP except PCM write in bank 0).
    reg [12:0] pcm_wr_ptr;
    assign sram0_men  = pcm_valid | pe_active;
    assign sram0_wen  = pcm_valid;
    assign sram0_ren  = pe_active;
    assign sram0_addr = pcm_valid ? pcm_wr_ptr : 13'd0;
    assign sram0_din  = {{16{pcm_in[15]}}, pcm_in};

    assign sram1_men  = pe_active;
    assign sram1_wen  = 1'b0;
    assign sram1_ren  = pe_active;
    assign sram1_addr = 13'd0;
    assign sram1_din  = 32'd0;

    assign sram2_men  = pe_active;
    assign sram2_wen  = 1'b0;
    assign sram2_ren  = pe_active;
    assign sram2_addr = 13'd0;
    assign sram2_din  = 32'd0;

    reg [2:0] hop_in_tick;
    reg [19:0] svc_cnt;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            fsm_state   <= ST_SLEEP;
            wake_irq    <= 1'b0;
            pcm_wr_ptr  <= 13'd0;
            hop_in_tick <= 3'd0;
            svc_cnt     <= 20'd0;
        end else begin
            wake_irq <= 1'b0;
            if (pcm_valid) begin
                pcm_wr_ptr <= pcm_wr_ptr + 13'd1; // wraps at 8192 words (16384 int16 samples)
            end
            if (frame_valid) begin
                hop_in_tick <= hop_in_tick + 3'd1;
            end
            case (fsm_state)
                ST_SLEEP: begin
                    svc_cnt <= 20'd0;
                    if (gate_live && frame_valid && (hop_in_tick == 3'd7)) begin
                        fsm_state <= cold_start_pulse ? ST_COLD_START : ST_WARM_STEP;
                    end
                end
                ST_COLD_START, ST_WARM_STEP: begin
                    svc_cnt <= svc_cnt + 20'd1;
                    // Transition placeholder driven by microcode sequencer once layer tables are loaded.
                    if (svc_cnt == 20'd127) begin
                        fsm_state <= (mac_acc_out >= wake_thresh_acc) ? ST_VERIFY : ST_SLEEP;
                    end
                end
                ST_VERIFY: begin
                    // Conditional VerifV8 stage (51,480 MACs; runs only on Stage-1 candidates).
                    if (mac_acc_out >= wake_thresh_acc) begin
                        fsm_state <= ST_WAKE_IRQ;
                    end else begin
                        fsm_state <= ST_SLEEP;
                    end
                end
                ST_WAKE_IRQ: begin
                    wake_irq  <= 1'b1;
                    fsm_state <= ST_SLEEP;
                end
                default: fsm_state <= ST_SLEEP;
            endcase
        end
    end

    // Suppress unused-signal warnings until full sequencer connects.
    wire _unused = &{1'b0, frame_env, hang_timer, high_streak, sram0_dout, sram1_dout[31:16], sram2_dout[31:16], req_valid, req_out};
endmodule
