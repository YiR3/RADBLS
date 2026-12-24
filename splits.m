clear;
clc;
close all;
addpath('./functions');

dataset = 'IP';  % Change only this line for PU or HOU.
switch dataset
    case 'IP'
        dataset_id = 1;
        load('Indian_pines_gt.mat','indian_pines_gt');
        load('Indian_pines_corrected.mat','indian_pines_corrected');
        img = double(indian_pines_corrected);
        gt = double(indian_pines_gt);
        specific_index = [2 3 5 6 8 10 11 12 14 15];
        [~,gt] = ismember(gt,specific_index);
    case 'PU'
        dataset_id = 2;
        load('PaviaU.mat','paviaU');
        load('PaviaU_gt.mat','paviaU_gt');
        img = double(paviaU);
        gt = double(paviaU_gt);
    case 'HOU'
        dataset_id = 3;
        load('Houston.mat','houston','houston_gt');
        img = double(houston);
        gt = double(houston_gt);
    otherwise
        error('Choose IP, PU or HOU.');
end
assert(isequal(size(gt),[size(img,1) size(img,2)]),'Image and label dimensions differ.');
c = max(gt(:));

GroundT = get_gt(gt);
train_num = 150;
for id = 1:30
    selected = false(size(GroundT,1),1);
    train_idx = [];
    for i = 1:c
        index = find(GroundT(:,2)==i);
        count = train_num;
        if numel(index)<train_num
            count = ceil(numel(index)/2);
        end
        randindex = index(randperm(numel(index)));
        chosen = randindex(1:count);
        selected(chosen) = true;
        train_idx = [train_idx; GroundT(chosen,1)]; %#ok<AGROW>
    end
    test_idx = GroundT(~selected,1);
    save(sprintf('%s_%02d.mat',dataset,id),'train_idx','test_idx');
end
fprintf('Saved %s_01.mat through %s_30.mat in %s\n',dataset,dataset,pwd);