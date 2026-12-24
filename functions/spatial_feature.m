function out = spatial_feature(img,s,r)
% Three iterations of the domain transform recursive filter.
% Gastal and Oliveira, SIGGRAPH 2011, equations 11 and 14.
out = double(img);
dx = 1 + (s/r)*abs(diff(out,1,2));
dy = 1 + (s/r)*abs(diff(out,1,1));
for iteration = 1:3
    sigma = s*sqrt(3)*2^(3-iteration)/sqrt(4^3-1);
    a = exp(-sqrt(2)/sigma);
    out = sweep(out,a.^dx);
    out = permute(sweep(permute(out,[2 1 3]), ...
        permute(a.^dy,[2 1 3])),[2 1 3]);
end
end

function x = sweep(x,w)
for j = 2:size(x,2)
    x(:,j,:) = x(:,j,:) + w(:,j-1,:).*(x(:,j-1,:)-x(:,j,:));
end
for j = size(x,2)-1:-1:1
    x(:,j,:) = x(:,j,:) + w(:,j,:).*(x(:,j+1,:)-x(:,j,:));
end
end