// Self-checking testbench verifying mac_pe_2x.v dual-MAC & Q31 dyadic requantizer
`timescale 1ns/1ps

module tb_mac_pe_2x;
    reg               clk = 1'b0;
    reg               rst_n = 1'b0;
    reg               mac_en = 1'b0;
    reg               acc_clear = 1'b0;
    reg               acc_load_bias = 1'b0;
    reg               act_is_unsigned = 1'b0;
    reg  signed [31:0] bias_in = 32'sd0;
    reg  [7:0]        act0 = 8'd0, act1 = 8'd0;
    reg  signed [7:0] w0 = 8'sd0, w1 = 8'sd0;
    wire signed [31:0] acc_out;
    reg               req_en = 1'b0;
    reg  signed [31:0] req_acc_in = 32'sd0;
    reg  signed [31:0] req_m = 32'sd0;
    reg  [4:0]        req_shift = 5'd0;
    reg               req_unsigned_out = 1'b0;
    wire              req_valid;
    wire signed [9:0] req_out;

    always #5 clk = ~clk;

    mac_pe_2x dut (
        .clk              (clk),
        .rst_n            (rst_n),
        .mac_en           (mac_en),
        .acc_clear        (acc_clear),
        .acc_load_bias    (acc_load_bias),
        .act_is_unsigned  (act_is_unsigned),
        .bias_in          (bias_in),
        .act0             (act0),
        .act1             (act1),
        .w0               (w0),
        .w1               (w1),
        .acc_out          (acc_out),
        .req_en           (req_en),
        .req_acc_in       (req_acc_in),
        .req_m            (req_m),
        .req_shift        (req_shift),
        .req_unsigned_out (req_unsigned_out),
        .req_valid        (req_valid),
        .req_out          (req_out)
    );

    integer errors;

    task check_req(input signed [31:0] acc, input signed [31:0] m, input [4:0] sh, input uo, input signed [9:0] exp);
        begin
            @(negedge clk);
            req_en           = 1'b1;
            req_acc_in       = acc;
            req_m            = m;
            req_shift        = sh;
            req_unsigned_out = uo;
            @(posedge clk);
            #1;
            if (!req_valid || req_out !== exp) begin
                $display("FAIL req: acc=%0d m=%0d sh=%0d uo=%0d got=%0d exp=%0d", acc, m, sh, uo, req_out, exp);
                errors = errors + 1;
            end
            req_en = 1'b0;
        end
    endtask

    initial begin
        errors = 0;
        #20 rst_n = 1'b1;

        // 1. Load bias and run signed INT8 dual-MAC
        @(negedge clk); acc_load_bias = 1'b1; bias_in = 32'sd100; @(posedge clk); #1;
        acc_load_bias = 1'b0;
        @(negedge clk);
        mac_en = 1'b1; act_is_unsigned = 1'b0;
        act0 = 8'hF6; w0 = -8'sd5;  // -10 * -5 = +50
        act1 = 8'd20; w1 = -8'sd3;  //  20 * -3 = -60
        @(posedge clk); #1;
        if (acc_out !== 32'sd90) begin
            $display("FAIL signed dual-MAC: got=%0d exp=90", acc_out);
            errors = errors + 1;
        end

        // 2. Unsigned UINT8 post-ReLU dual-MAC (act0 = 240 must NOT sign-extend to -16!)
        @(negedge clk);
        act_is_unsigned = 1'b1;
        act0 = 8'd240; w0 = 8'sd2;  // 480
        act1 = 8'd200; w1 = -8'sd1; // -200
        @(posedge clk); #1;
        mac_en = 1'b0;
        if (acc_out !== 32'sd370) begin
            $display("FAIL unsigned dual-MAC: got=%0d exp=370", acc_out);
            errors = errors + 1;
        end

        // 3. Q31 dyadic requantizer checks (rounding, clamp unsigned [0,255], signed [-127,127])
        // (1000 * 1073741824 + 2^30) >>> 31 = 500
        check_req(32'sd1000,   32'sd1073741824, 5'd31, 1'b1,  10'sd500 > 10'sd255 ? 10'sd255 : 10'sd500);
        // (300 * 1073741824 + 2^30) >>> 31 = 150
        check_req(32'sd300,    32'sd1073741824, 5'd31, 1'b1,  10'sd150);
        // Negative into unsigned ReLU -> clamp 0
        check_req(-32'sd500,   32'sd1073741824, 5'd31, 1'b1,  10'sd0);
        // Negative into signed INT8 -> -127 clamp
        check_req(-32'sd500,   32'sd1073741824, 5'd31, 1'b0, -10'sd127);
        // Real V8 b0.f_dw_unrolled style multiplier: (12345 * 14164901 + 2^30) >>> 31 = 81
        check_req(32'sd12345,  32'sd14164901,   5'd31, 1'b0,  10'sd81);

        if (errors == 0)
            $display("PASS tb_mac_pe_2x: signed/unsigned dual-MAC & Q31 dyadic requant verified");
        else
            $fatal(1, "FAIL tb_mac_pe_2x with %0d errors", errors);
        $finish;
    end
endmodule
