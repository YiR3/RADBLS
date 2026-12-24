function fimg = pca_epf(img)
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
end