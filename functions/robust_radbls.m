function W = robust_radbls(A,y,Y)
% Full RADBLS for the robustness experiment. Group by the observed labels.
sigma = 3.39;
alpha = 1e-2;
gamma = 1e-2;
beta = 1e-5;
lambda = 0.1;
c = size(Y,2);
B = 2*Y-1;

G = exp(-pdist2(A,A,'squaredeuclidean')/sigma).*(y==y');
L = spdiags(sum(G,2),0,numel(y),numel(y))-sparse(G);

% Solve in the numerical row space of the broad feature matrix.
[P,S,Q] = svd(A,'econ');
sv = diag(S);
keep = sv > max(size(A))*eps(max(sv));
P = P(:,keep);
Q = Q(:,keep);
sv = sv(keep);
basis = P.*sv';
D = diag(sv.^2) + beta*((sv*sv').*(P'*(L*P)));
[U,d] = eig((D+D')/2,'vector');

W = (P'*Y)./sv;
T = Y;
M = zeros(size(Y));
FW = basis*W;
prev = inf;
for iter = 1:60
    mu = (Y'*T)./sum(Y,1)';
    T = ((1+gamma)*FW + alpha*(Y+B.*M) + lambda*mu(y,:)) / ...
        ((1+alpha+lambda)*eye(c) + gamma*(W'*W));
    [R,q] = eig(gamma*(T'*T),'vector');
    den = d+q';
    assert(all(den(:)>0));
    W = U*(((1+gamma)*(U'*(basis'*T))*R)./den)*R';
    M = max((T-Y).*B,0);
    FW = basis*W;
    mu = (Y'*T)./sum(Y,1)';
    obj = norm(T-FW,'fro')^2 + alpha*norm(T-Y-B.*M,'fro')^2 ...
        + beta*sum(sum(FW.*(L*FW))) + gamma*norm(T*W'-basis,'fro')^2 ...
        + lambda*norm(T-mu(y,:),'fro')^2;
    if abs(prev-obj)<1e-6, break; end
    prev = obj;
end
W = Q*W;
end