%% ============================================================
%  物理约束 vs 纯数据驱动：装调量预测的物理可信度对比
%  ============================================================
clear; clc; close all;
rng(42);

%% 1. 仿真数据生成
fprintf('=== 步骤1：生成仿真数据 ===\n');
N = 64;
n_samples = 8000;
train_ratio = 0.6; val_ratio = 0.2;
a_range = 0.2;

[Xg, Yg] = meshgrid(linspace(-1,1,N), linspace(-1,1,N));
[theta, rho] = cart2pol(Xg, Yg);
pupil_mask = rho <= 1;
Z_basis = zeros(N, N, 4);
Z_basis(:,:,1) = (2*rho.^2 - 1) .* pupil_mask;
Z_basis(:,:,2) = rho.^2 .* cos(2*theta) .* pupil_mask;
Z_basis(:,:,3) = (3*rho.^3 - 2*rho) .* cos(theta) .* pupil_mask;
Z_basis(:,:,4) = (6*rho.^4 - 6*rho.^2 + 1) .* pupil_mask;

A_true = (rand(n_samples, 4) - 0.5) * 2 * a_range;
PSF_all = zeros(N, N, n_samples, 'single');
for i = 1:n_samples
    phase = zeros(N, N);
    for k = 1:4
        phase = phase + A_true(i,k) * Z_basis(:,:,k);
    end
    pupil_func = pupil_mask .* exp(1i * 2*pi * phase);
    psf = abs(fftshift(fft2(ifftshift(pupil_func)))).^2;
    psf = psf / sum(psf(:));
    psf = psf + 0.01 * randn(N) * mean(psf(:));
    PSF_all(:,:,i) = single(psf);
end

n_train = round(n_samples * train_ratio);
n_val = round(n_samples * val_ratio);
idx = randperm(n_samples);
train_idx = idx(1:n_train);
val_idx = idx(n_train+1:n_train+n_val);
test_idx = idx(n_train+n_val+1:end);

PSF_train = PSF_all(:,:,train_idx);  A_train = A_true(train_idx,:);
PSF_val   = PSF_all(:,:,val_idx);    A_val   = A_true(val_idx,:);
PSF_test  = PSF_all(:,:,test_idx);   A_test  = A_true(test_idx,:);
fprintf('训练集: %d, 验证集: %d, 测试集: %d\n', n_train, n_val, length(test_idx));

%% 2. 构建网络
fprintf('=== 步骤2：构建网络 ===\n');
net_A = createBackbone();
net_B = createBackbone();

%% 3. 训练
fprintf('=== 步骤3：训练模型A（纯数据驱动）===\n');
num_epochs = 60; mini_batch = 32; learn_rate = 1e-3; lambda_phys = 0.1;

PSF_train_dl = dlarray(reshape(PSF_train, [N, N, 1, n_train]), 'SSCB');
A_train_dl   = dlarray(A_train', 'CB');
PSF_val_dl   = dlarray(reshape(PSF_val, [N, N, 1, n_val]), 'SSCB');
A_val_dl     = dlarray(A_val', 'CB');

Z_flat = reshape(Z_basis, [], 4);
pupil_flat = pupil_mask(:);

[net_A, train_loss_hist_A, val_loss_hist_A] = train_model(net_A, PSF_train_dl, A_train_dl, ...
    PSF_val_dl, A_val_dl, Z_flat, pupil_flat, N, num_epochs, mini_batch, learn_rate, lambda_phys, false);

fprintf('=== 步骤3b：训练模型B（物理约束）===\n');
net_B = createBackbone();
[net_B, train_loss_hist_B, val_loss_hist_B] = train_model(net_B, PSF_train_dl, A_train_dl, ...
    PSF_val_dl, A_val_dl, Z_flat, pupil_flat, N, num_epochs, mini_batch, learn_rate, lambda_phys, true);

%% 4. 评估
fprintf('=== 步骤4：评估 ===\n');
PSF_test_dl = dlarray(reshape(PSF_test, [N, N, 1, size(PSF_test,3)]), 'SSCB');
A_pred_A = extractdata(predict(net_A, PSF_test_dl))';
A_pred_B = extractdata(predict(net_B, PSF_test_dl))';

mae_A = mean(abs(A_pred_A - A_test), 'all');
mae_B = mean(abs(A_pred_B - A_test), 'all');
rms_A = sqrt(mean((A_pred_A - A_test).^2, 2));
rms_B = sqrt(mean((A_pred_B - A_test).^2, 2));

fprintf('\n模型A（纯数据驱动）：MAE = %.6f waves, 残余RMS均值 = %.6f waves\n', mae_A, mean(rms_A));
fprintf('模型B（物理约束）：  MAE = %.6f waves, 残余RMS均值 = %.6f waves\n', mae_B, mean(rms_B));

mse_A = mean((A_pred_A - A_test).^2, 2);
mse_B = mean((A_pred_B - A_test).^2, 2);
type_I = (mse_A < mse_B) & (rms_B < rms_A);
fprintf('\n“MSE指标误导”样本（A的MSE更低但B的残余RMS更低）占比: %.2f%%\n', 100 * sum(type_I) / length(test_idx));
fprintf('注：若占比为0，说明两个模型在样本级排序上高度一致，可报告“本实验条件下未观察到指标错位”。\n');

%% 5. 可视化
figure;
subplot(1,2,1);
plot(train_loss_hist_A, 'b-', 'LineWidth', 1.5); hold on;
plot(val_loss_hist_A, 'b--', 'LineWidth', 1.5);
xlabel('Epoch'); ylabel('Loss'); title('模型A（纯数据驱动）'); legend('Train','Val'); grid on;
subplot(1,2,2);
plot(train_loss_hist_B, 'r-', 'LineWidth', 1.5); hold on;
plot(val_loss_hist_B, 'r--', 'LineWidth', 1.5);
xlabel('Epoch'); ylabel('Loss'); title('模型B（物理约束）'); legend('Train','Val'); grid on;

%% ==================== 函数定义 ====================
function net = createBackbone()
    layers = [
        imageInputLayer([64 64 1], 'Name','input','Normalization','none')
        convolution2dLayer(5,32,'Padding','same','Name','conv1')
        reluLayer('Name','relu1')
        maxPooling2dLayer(2,'Stride',2,'Name','pool1')
        convolution2dLayer(3,64,'Padding','same','Name','conv2')
        reluLayer('Name','relu2')
        maxPooling2dLayer(2,'Stride',2,'Name','pool2')
        convolution2dLayer(3,128,'Padding','same','Name','conv3')
        reluLayer('Name','relu3')
        fullyConnectedLayer(256,'Name','fc1')
        reluLayer('Name','relu4')
        fullyConnectedLayer(4,'Name','fc_out')
    ];
    net = dlnetwork(layerGraph(layers));
end

function [net, train_hist, val_hist] = train_model(net, PSF_tr, A_tr, PSF_va, A_va, ...
        Z_flat, pupil_flat, N, num_epochs, mini_batch, learn_rate, lambda_phys, use_physics)
    num_train = size(A_tr, 2); num_val = size(A_va, 2);
    train_hist = zeros(num_epochs,1); val_hist = zeros(num_epochs,1);
    avgGrad = []; avgSqGrad = []; iter = 0;
    for epoch = 1:num_epochs
        idx = randperm(num_train);
        epoch_loss = 0;
        for b = 1:mini_batch:num_train
            batch_idx = idx(b:min(b+mini_batch-1, num_train));
            X_batch = PSF_tr(:,:,:,batch_idx);
            Y_batch = A_tr(:,batch_idx);
            [loss, grads] = dlfeval(@model_loss_grads, net, X_batch, Y_batch, ...
                Z_flat, pupil_flat, N, lambda_phys, use_physics);
            iter = iter + 1;
            [net, avgGrad, avgSqGrad] = adamupdate(net, grads, avgGrad, avgSqGrad, iter, learn_rate);
            epoch_loss = epoch_loss + double(loss) * length(batch_idx);
        end
        train_hist(epoch) = epoch_loss / num_train;
        Y_pred_val = predict(net, PSF_va);
        val_hist(epoch) = mean((extractdata(Y_pred_val) - extractdata(A_va)).^2, 'all');
        if mod(epoch,10)==0 || epoch==1
            fprintf('  Epoch %d/%d, Train Loss: %.6f, Val Loss: %.6f\n', epoch, num_epochs, train_hist(epoch), val_hist(epoch));
        end
    end
end

function [loss, grads] = model_loss_grads(net, X, Y, Z_flat, pupil_flat, N, lambda_phys, use_physics)
    Y_pred = forward(net, X);
    diff_pred = Y_pred - Y;
    loss_data = mean(diff_pred.^2, 'all');
    loss = loss_data;
    if use_physics
        batch_size = size(Y_pred, 2);
        phys_loss = 0;
        for i = 1:batch_size
            % 取出普通数值数组，断开 dlarray 标签后再做矩阵乘法
            a_pred_val = extractdata(Y_pred(:,i));   % [4,1] 普通 double
            phase_flat = Z_flat * a_pred_val;         % 普通矩阵乘，无标签冲突
            phase_2d = reshape(phase_flat, [N, N]);
            pupil_func = reshape(pupil_flat, [N, N]) .* exp(1i * 2*pi * phase_2d);
            psf_recon = abs(fftshift(fft2(ifftshift(pupil_func)))).^2;
            psf_recon = psf_recon / sum(psf_recon(:));
            psf_in = extractdata(X(:,:,1,i));         % 同样取普通数组
            phys_loss = phys_loss + mean((psf_recon(:) - psf_in(:)).^2);
        end
        phys_loss = phys_loss / batch_size;
        % 注意：这里 phys_loss 是普通 double，需转回 dlarray 才能与 loss_data 相加
        loss = loss_data + lambda_phys * dlarray(phys_loss);
    end
    grads = dlgradient(loss, net.Learnables);
end