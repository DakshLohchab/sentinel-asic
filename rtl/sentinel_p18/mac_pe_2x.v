// Opt2a dual-MAC processing element (2 x INT8/UINT8 x INT8 -> INT32 accumulator)
// + bit-exact Q31 dyadic requantizer matching sentinel/p18/qat.py:_req_i32():
//   out = clip((acc * req_m + (1 << (req_shift - 1))) >>> req_shift, qmin, qmax)
// Supports both signed INT8 activations ([-127, 127]) and unsigned UINT8 post-ReLU ([0, 255]).
`timescale 1ns/1ps

module mac_pe_2x (
    input  wire               clk,
    input  wire               rst_n,
    // Dual-MAC accumulation control
    input  wire               mac_en,
    input  wire               acc_clear,
    input  wire               acc_load_bias,
    input  wire               act_is_unsigned, // 1 = UINT8 [0,255], 0 = INT8 [-127,127]
    input  wire signed [31:0] bias_in,
    input  wire [7:0]         act0,
    input  wire [7:0]         act1,
    input  wire signed [7:0]  w0,
    input  wire signed [7:0]  w1,
    output reg  signed [31:0] acc_out,
    // Q31 dyadic requantize interface (matches sentinel/p18/qat.py:_req_i32)
    input  wire               req_en,
    input  wire signed [31:0] req_acc_in,
    input  wire signed [31:0] req_m,           // 0 <= M < 2^31
    input  wire [4:0]         req_shift,       // 0..31
    input  wire               req_unsigned_out,// 1 = clamp [0, 255], 0 = clamp [-127, 127]
    output reg                req_valid,
    output reg  signed [9:0]  req_out          // fits [-127, 255]
);
    // Zero-extend when unsigned, sign-extend when signed -> 9-bit signed operands.
    wire signed [8:0] a0_s = act_is_unsigned ? $signed({1'b0, act0}) : $signed({act0[7], act0});
    wire signed [8:0] a1_s = act_is_unsigned ? $signed({1'b0, act1}) : $signed({act1[7], act1});

    wire signed [16:0] p0 = a0_s * w0;
    wire signed [16:0] p1 = a1_s * w1;
    wire signed [31:0] psum = {{15{p0[16]}}, p0} + {{15{p1[16]}}, p1};

    // Q31 dyadic requantize: signed 64-bit product + round half-up + arithmetic right shift.
    wire signed [63:0] m64   = {{32{req_m[31]}}, req_m};
    wire signed [63:0] acc64 = {{32{req_acc_in[31]}}, req_acc_in};
    wire signed [63:0] rnd64 = (req_shift > 5'd0) ? (64'sd1 <<< (req_shift - 5'd1)) : 64'sd0;
    wire signed [63:0] prod  = acc64 * m64 + rnd64;
    wire signed [63:0] shft  = prod >>> req_shift;

    wire signed [9:0] clamped = req_unsigned_out ?
        ((shft < 64'sd0)   ? 10'sd0   : (shft > 64'sd255) ? 10'sd255 : shft[9:0]) :
        ((shft < -64'sd127) ? -10'sd127 : (shft > 64'sd127) ? 10'sd127 : shft[9:0]);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc_out   <= 32'sd0;
            req_valid <= 1'b0;
            req_out   <= 10'sd0;
        end else begin
            if (acc_clear) begin
                acc_out <= 32'sd0;
            end else if (acc_load_bias) begin
                acc_out <= bias_in;
            end else if (mac_en) begin
                acc_out <= acc_out + psum;
            end

            req_valid <= req_en;
            if (req_en) begin
                req_out <= clamped;
            end
        end
    end
endmodule
