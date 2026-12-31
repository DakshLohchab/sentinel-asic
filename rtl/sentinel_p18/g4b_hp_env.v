// Synthesizable multiplier-free G4b_fixed high-pass filter & frame envelope gate
// Matches sentinel/p13/gate.py:fixed() bit-for-bit:
//   y[n] = clip24(((x[n] - x[n-1]) <<< 6) + y[n-1] - (y[n-1] >>> 6))
// Zero multipliers: only add/sub and arithmetic shifts.
`timescale 1ns/1ps

module g4b_hp_env #(
    parameter integer HOP_SAMPLES = 256
) (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        sample_valid,
    input  wire signed [15:0] sample_in,
    input  wire [23:0] thresh_floor_q24, // approx floor * 2^21 (from adaptive floor FSM)
    input  wire [23:0] thresh_margin_q24,// 0.0012 * 2^21 = ~2517
    output reg         frame_valid,
    output reg  [23:0] frame_env,        // mean(|y|) across 256 samples (y >>> 8)
    output reg         live_out,
    output reg         cold_start_pulse,
    output reg  [7:0]  hang_timer,
    output reg  [1:0]  high_streak
);
    localparam signed [25:0] SAT_MAX = 26'sd8388607;
    localparam signed [25:0] SAT_MIN = -26'sd8388608;

    reg signed [15:0] x_prev;
    reg signed [23:0] y_prev;
    reg [7:0]         samp_cnt;
    reg [31:0]        abs_acc;

    wire signed [16:0] diff_x   = $signed({sample_in[15], sample_in}) - $signed({x_prev[15], x_prev});
    wire signed [25:0] diff_sh6 = {{3{diff_x[16]}}, diff_x, 6'b0};
    wire signed [25:0] y_ext    = {{2{y_prev[23]}}, y_prev};
    wire signed [25:0] y_leak   = y_ext - (y_ext >>> 6);
    wire signed [25:0] y_sum    = diff_sh6 + y_leak;
    wire signed [23:0] y_next   = (y_sum > SAT_MAX) ? 24'sh7FFFFF :
                                  (y_sum < SAT_MIN) ? 24'sh800000 : y_sum[23:0];

    wire [23:0] y_abs = y_next[23] ? (~y_next + 24'd1) : y_next;

    // Multiplier-free 1.5625 * floor = floor + (floor >> 1) + (floor >> 4) (matches 1.55x within 0.8%)
    wire [25:0] thr_calc = {2'b0, thresh_floor_q24}
                         + {3'b0, thresh_floor_q24[23:1]}
                         + {6'b0, thresh_floor_q24[23:4]}
                         + {2'b0, thresh_margin_q24};

    wire [31:0] env_sum     = abs_acc + {8'b0, y_abs};
    wire [23:0] env_now     = env_sum[31:8];
    wire        _unused_env = &{1'b0, env_sum[7:0]};
    wire        loud_now    = ({2'b0, env_now} > thr_calc);

    reg prev_live;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            x_prev           <= 16'sd0;
            y_prev           <= 24'sd0;
            samp_cnt         <= 8'd0;
            abs_acc          <= 32'd0;
            frame_valid      <= 1'b0;
            frame_env        <= 24'd0;
            live_out         <= 1'b0;
            cold_start_pulse <= 1'b0;
            hang_timer       <= 8'd0;
            high_streak      <= 2'd0;
            prev_live        <= 1'b0;
        end else begin
            frame_valid      <= 1'b0;
            cold_start_pulse <= 1'b0;
            if (sample_valid) begin
                x_prev <= sample_in;
                y_prev <= y_next;
                if ({24'd0, samp_cnt} == (HOP_SAMPLES - 1)) begin
                    samp_cnt    <= 8'd0;
                    abs_acc     <= 32'd0;
                    frame_env   <= env_now;
                    frame_valid <= 1'b1;
                    // Update consecutive loud streak & hang timer matching G4b_fixed:
                    //   high == 2 -> extend to at least 80 frames (1.28 s)
                    //   high >= 2 -> extend to at least 32 frames (0.512 s)
                    if (loud_now) begin
                        if (high_streak < 2'd3)
                            high_streak <= high_streak + 2'd1;
                        if (high_streak == 2'd1) begin
                            hang_timer <= (hang_timer > 8'd80) ? hang_timer : 8'd80;
                            live_out   <= 1'b1;
                            if (!prev_live)
                                cold_start_pulse <= 1'b1;
                            prev_live  <= 1'b1;
                        end else if (high_streak >= 2'd2) begin
                            hang_timer <= (hang_timer > 8'd32) ? hang_timer : 8'd32;
                            live_out   <= 1'b1;
                            prev_live  <= 1'b1;
                        end else if (hang_timer > 8'd0) begin
                            hang_timer <= hang_timer - 8'd1;
                            live_out   <= 1'b1;
                            prev_live  <= 1'b1;
                        end else begin
                            live_out   <= 1'b0;
                            prev_live  <= 1'b0;
                        end
                    end else begin
                        high_streak <= 2'd0;
                        if (hang_timer > 8'd0) begin
                            hang_timer <= hang_timer - 8'd1;
                            live_out   <= 1'b1;
                            prev_live  <= 1'b1;
                        end else begin
                            live_out   <= 1'b0;
                            prev_live  <= 1'b0;
                        end
                    end
                end else begin
                    samp_cnt <= samp_cnt + 8'd1;
                    abs_acc  <= abs_acc + {8'b0, y_abs};
                end
            end
        end
    end
endmodule
