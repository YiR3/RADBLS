function hits=nearest(A,V,y,z)
A=A./max(vecnorm(A,2,2),eps); V=V./max(vecnorm(V,2,2),eps);
assert(all(isfinite(V(:))) && all(isfinite(A(:))));
hits=0;
for first=1:2048:numel(z)
 ix=first:min(first+2047,numel(z)); [~,p]=max(A*V(ix,:)',[],1);
 hits=hits+nnz(y(p(:))==z(ix));
end
end
