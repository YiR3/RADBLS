clear;
clc;
close all;
rng(13);
addpath('./functions');

ids = 1:30;
load('Indian_pines_gt.mat','indian_pines_gt');
load('Indian_pines_corrected.mat','indian_pines_corrected');
img = double(indian_pines_corrected);
gt = double(indian_pines_gt);
specific_index = [2 3 5 6 8 10 11 12 14 15];
[~,gt] = ismember(gt,specific_index);
assert(isequal(size(gt),[size(img,1) size(img,2)]),'Image and label dimensions differ.');
c = max(gt(:));

w = [10 10 50];
snr_db = [30 20 10];
rates = [0 5 10 20];
conditions = {'clean','label05','label10','label20','snr30','snr20','snr10'};
scores = zeros(numel(ids),numel(conditions));
clean = pca_epf(img);
signal_norm = norm(img(:));

for r = 1:numel(ids)
    id = ids(r);
    split = load(sprintf('IP_%02d.mat',id));
    train_idx = split.train_idx(:);
    test_idx = split.test_idx(:);
    train_label = gt(train_idx);
    test_label = gt(test_idx);

    % Condition 0 uses clean spectra for the baseline and label noise.
    for k = 0:3
        if k == 0
            fimg = clean;
            label_rates = rates;
        else
            % Add zero-mean Gaussian noise before PCA-EPF extraction.
            rng(811000+10*id+k,'twister');
            noise = randn(size(img),'single');
            gain = signal_norm / (norm(double(noise(:))) * 10^(snr_db(k)/20));
            noisy_img = img + gain*double(noise);
            clear noise
            fimg = pca_epf(noisy_img);
            clear noisy_img
            label_rates = 0;
        end
        train_data = fimg(:,train_idx);
        test_data = fimg(:,test_idx);
        rng(59000+id,'twister');
        [A,A_test] = bls_train(train_data',test_data',1,w(1),w(2),w(3));

        for j = 1:numel(label_rates)
            y = train_label;
            if k == 0
                col = j;
                % Use nested corruption sets and never change test labels.
                rng(74100+id,'twister');
                for i = 1:c
                    pool = find(train_label==i);
                    n = numel(pool);
                    chosen = pool(randperm(n));
                    other = randi(c-1,n,1);
                    other = other + (other>=i);
                    count = round(n*label_rates(j)/100);
                    y(chosen(1:count)) = other(1:count);
                end
            else
                col = numel(rates)+k;
            end
            Y = full(sparse(1:numel(y),y,1,numel(y),c));
            W = robust_radbls(A,y,Y);
            hits = nearest(A*W,A_test*W,y,test_label);
            scores(r,col) = 100*hits/numel(test_label);
            fprintf('IP_%02d %s RADBLS OA = %.4f %%\n',id,conditions{col},scores(r,col));
        end
    end
end

results = struct();
for j = 1:numel(conditions)
    name = conditions{j};
    results.(name) = save_results('IP',['robustness_' name],ids, scores(:,j),{'RADBLS_OA'});
end