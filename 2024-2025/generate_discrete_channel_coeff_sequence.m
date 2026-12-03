function h = generate_ray_coeff_sequence(N, h_init)

c = 0.999;
R_h = 1;
var_e = (1 - c^2) * R_h;

gen_e = @(N)  sqrt(var_e / 2) * (randn(N, 1) + 1j * randn(N, 1));

if isinf(h_init)
    ignore_num = ceil(1 / (1 - c));
    h_init = 1;
else
    ignore_num = 0;
end

e = gen_e(ignore_num + 1);
for k = 1 : ignore_num + 1
    h_init = c * h_init + e(k);
end

h = zeros(N, 1);
h(1) = h_init;
e = gen_e(N);
for k = 2 : N
    h(k) = c * h(k-1) + e(k);
end

end
