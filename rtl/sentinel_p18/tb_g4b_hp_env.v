// Self-checking testbench verifying g4b_hp_env.v bit-exact against sentinel/p13/gate.py:fixed()
`timescale 1ns/1ps

module tb_g4b_hp_env;
    reg         clk = 1'b0;
    reg         rst_n = 1'b0;
    reg         sample_valid = 1'b0;
    reg  signed [15:0] sample_in = 16'sd0;
    reg  [23:0] thresh_floor_q24 = 24'd1000;
    reg  [23:0] thresh_margin_q24 = 24'd2517;
    wire        frame_valid;
    wire [23:0] frame_env;
    wire        live_out;
    wire        cold_start_pulse;
    wire [7:0]  hang_timer;
    wire [1:0]  high_streak;

    always #5 clk = ~clk;

    g4b_hp_env dut (
        .clk               (clk),
        .rst_n             (rst_n),
        .sample_valid      (sample_valid),
        .sample_in         (sample_in),
        .thresh_floor_q24  (thresh_floor_q24),
        .thresh_margin_q24 (thresh_margin_q24),
        .frame_valid       (frame_valid),
        .frame_env         (frame_env),
        .live_out          (live_out),
        .cold_start_pulse  (cold_start_pulse),
        .hang_timer        (hang_timer),
        .high_streak       (high_streak)
    );

    integer i, f, errors, seen_live, seen_cold;
    reg signed [31:0] py_y, py_diff, py_leak, py_sum;
    reg signed [15:0] py_prev;
    reg [31:0] py_abs, py_env;
    reg [23:0] py_y_abs;

    task push_sample(input signed [15:0] s);
        begin
            // Golden reference matching sentinel/p13/gate.py:fixed()
            py_diff = ($signed(s) - $signed(py_prev)) <<< 6;
            py_leak = py_y - (py_y >>> 6);
            py_sum  = py_diff + py_leak;
            if (py_sum > 32'sd8388607)       py_y = 32'sd8388607;
            else if (py_sum < -32'sd8388608) py_y = -32'sd8388608;
            else                             py_y = py_sum;
            py_prev = s;
            py_y_abs = py_y[23] ? (~py_y[23:0] + 24'd1) : py_y[23:0];
            py_abs = py_abs + {8'b0, py_y_abs};

            @(negedge clk);
            sample_valid = 1'b1;
            sample_in    = s;
            @(posedge clk);
            #1;
            if (frame_valid) begin
                py_env = py_abs >> 8;
                if (frame_env !== py_env[23:0]) begin
                    $display("FAIL frame env mismatch: rtl=%0d py=%0d", frame_env, py_env[23:0]);
                    errors = errors + 1;
                end
                py_abs = 32'd0;
                if (live_out) seen_live = seen_live + 1;
                if (cold_start_pulse) seen_cold = seen_cold + 1;
            end
        end
    endtask

    initial begin
        errors = 0; seen_live = 0; seen_cold = 0;
        py_y = 0; py_prev = 0; py_abs = 0;
        #20 rst_n = 1'b1;

        // 1. Two silence hops -> must stay asleep (live_out == 0).
        for (i = 0; i < 512; i = i + 1) push_sample(16'sd0);
        if (seen_live !== 0) begin
            $display("FAIL expected silence sleep, got seen_live=%0d", seen_live);
            errors = errors + 1;
        end

        // 2. Three loud alternating-sign hops -> must trigger cold_start_pulse and live_out == 1.
        for (f = 0; f < 3; f = f + 1) begin
            for (i = 0; i < 256; i = i + 1) begin
                push_sample((i[0] ? 16'sd6000 : -16'sd6000));
            end
        end
        if (seen_cold !== 1 || !live_out) begin
            $display("FAIL expected cold=1 & live=1, got seen_cold=%0d live=%0d", seen_cold, live_out);
            errors = errors + 1;
        end

        // 3. Return to silence for 85 hops -> hang timer must decay and return to sleep.
        for (i = 0; i < 85 * 256; i = i + 1) push_sample(16'sd0);
        if (live_out !== 1'b0) begin
            $display("FAIL expected return to sleep after hang decay, hang=%0d", hang_timer);
            errors = errors + 1;
        end

        if (errors == 0)
            $display("PASS tb_g4b_hp_env: bit-exact HP env, sleep/wake/hang verified (seen_cold=%0d, seen_live=%0d)", seen_cold, seen_live);
        else
            $fatal(1, "FAIL tb_g4b_hp_env with %0d errors", errors);
        $finish;
    end
endmodule
