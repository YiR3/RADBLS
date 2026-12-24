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
c = max(gt(:));

alpha = 1e-2;
beta = 1e-5;
gamma = 1e-2;
lambda = 1e-1;
N1 = 10;
Ng = 10;
N2 = 50;
s = 1;
epsilon = 0.1;

[no_lines,no_rows,~] = size(img);
img2 = average_fusion(img,15);
no_bands = size(img2,3);
fimg = reshape(img2,[no_lines*no_rows,no_bands]);
fimg = scale_new(fimg);
fimg = reshape(fimg,[no_lines,no_rows,no_bands]);

fimg1 = spatial_feature(fimg,115,0.6);
fimg2 = spatial_feature(fimg,200,0.9);
fimg3 = spatial_feature(fimg,30,0.3);
f_fimg = cat(3,fimg1,fimg2,fimg3);
fimg = PCA_img(f_fimg,30);
fimg = double(ToVector(fimg)');
clear img2 fimg1 fimg2 fimg3 f_fimg

scores = zeros(numel(ids),3);
for r = 1:numel(ids)
    id = ids(r);
    split = load(sprintf('IP_%02d.mat',id));
    train_idx = split.train_idx(:);
    test_idx = split.test_idx(:);
    assert(issorted(gt(train_idx)),'Training indices must be grouped by class.');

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

    rng(12+id,'twister');
    [A,A_test] = bls_train(train_data',test_data',s,N1,Ng,N2);
    Y = H_train';
    [W,M,T,loss] = radbls(A,c,Y,Train_num,gamma,alpha,beta,lambda,epsilon);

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
    scores(r,:) = [OA AA Kappa];
    fprintf('IP_%02d  OA = %.4f %%  AA = %.4f %%  Kappa = %.6f\n',id,OA,AA,Kappa);
end
results = save_results('IP','main',ids,scores,{'OA','AA','Kappa'});