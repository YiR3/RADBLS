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

% Use the same classifier settings for both inputs.
alpha = 0.01;
beta = 0.01;
gamma = 0.01;
lambda = 0.01;
epsilon = 1e-6;
N1 = 10;
Ng = 10;
N2 = 50;
s = 1;

spectral = scale_new(ToVector(img))';
spatial = pca_epf(img);
modes = {'spectral','pca_epf'};
scores = zeros(numel(ids),6);
for r = 1:numel(ids)
    id = ids(r);
    split = load(sprintf('IP_%02d.mat',id));
    train_idx = split.train_idx(:);
    test_idx = split.test_idx(:);
    assert(issorted(gt(train_idx)),'Training indices must be grouped by class.');
    for mode = 1:2
        if mode == 1
            fimg = spectral;
        else
            fimg = spatial;
        end
        train_data = fimg(:,train_idx);
        test_data = fimg(:,test_idx);
        train_label = gt(train_idx);
        test_label = gt(test_idx);

        H_train = zeros(c,size(train_data,2));
        class_count = zeros(1,c);
        for i = 1:size(train_data,2)
            H_train(train_label(i),i) = 1;
        end
        for i = 1:c
            class_count(i) = sum(train_label==i);
        end
        Train_num = [0,class_count];

        rng(59000+id,'twister');
        [A,A_test] = bls_train(train_data',test_data',s,N1,Ng,N2);
        Y = H_train';
        [W,M,T,loss] = radbls(A,c,Y,Train_num,gamma,alpha,beta,lambda,epsilon,60);

        T_train = A * W;
        T_test = A_test * W;
        train_norm = sqrt(sum(T_train .* T_train,2));
        train_norm(train_norm == 0) = eps;
        T_train = T_train ./ train_norm;
        mdl = fitcknn(T_train,train_label);

        test_norm = sqrt(sum(T_test .* T_test,2));
        test_norm(test_norm == 0) = eps;
        T_test = T_test ./ test_norm;
        class_test = predict(mdl,T_test);

        C = accumarray([test_label,class_test],1,[c,c]);
        OA = mean(test_label == class_test)*100;
        AA = mean(diag(C)./sum(C,2),'omitnan')*100;
        pe = sum(C,1)*sum(C,2)/numel(test_label)^2;
        Kappa = (OA/100-pe)/(1-pe);
        scores(r,3*(mode-1)+(1:3)) = [OA AA Kappa];
        fprintf('IP_%02d %s OA = %.4f %%\n',id,modes{mode},OA);
    end
end
results = save_results('IP','feature_ablation',ids,scores, {'Spectral_OA','Spectral_AA','Spectral_Kappa','PCA_EPF_OA','PCA_EPF_AA','PCA_EPF_Kappa'});