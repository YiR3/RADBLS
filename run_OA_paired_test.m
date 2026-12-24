function run_OA_paired_test()

root = fileparts(mfilename('fullpath'));
requiredN = 30;
P = pairedTest(fullfile(root,'input_pairs.csv'),requiredN);
writetable(P,fullfile(root,'paired_OA_results.csv'));
fprintf('Paired OA tests: %d valid comparisons out of %d rows.\n', ...
    nnz(isfinite(P.p_Holm)),height(P));
end

function validateKeys(keys)
assert(~any(ismissing(keys),'all') && all(strlength(keys)>0,'all'),'Empty key.');
assert(size(unique(keys,'rows'),1)==size(keys,1),'Duplicate dataset/method or split ID.');
end

function [t,p,lo,hi,status]=paired(a,b)
d=a-b;
if std(d)<=32*eps(max([1;abs(a);abs(b)]))
    t=NaN; p=NaN; lo=NaN; hi=NaN; status="zero_variance";return
end
[~,p,ci,stats]=ttest(a,b,'Alpha',0.05,'Tail','both');
t=stats.tstat; lo=ci(1); hi=ci(2);status="ok";
end

function s=stars(p)
if ~isfinite(p), s="NA";
elseif p<0.001, s="***";
elseif p<0.01, s="**";
elseif p<0.05, s="*";
else, s="ns";
end
end

function P=pairedTest(file,requiredN)
opts=detectImportOptions(file,'VariableNamingRule','preserve');
opts=setvartype(opts,opts.VariableNames,'string');
T=readtable(file,opts);
names=string(T.Properties.VariableNames);
assert(isequal(names(1:2),["Dataset","SplitID"]) && nnz(names=="RADBLS")==1,'Check paired headers.');
keys=strip(T{:,1:2}); validateKeys(keys);
assert(all(ismember(keys(:,1),["IP","PU","HOU"])),'Unknown dataset.');
txt=strip(T{:,3:end}); x=str2double(txt);
empty=ismissing(txt) | strlength(txt)==0;
assert(all(empty | (isfinite(x) & x>=0 & x<=100),'all') && isreal(x),'Scores must be numeric percentages or blank.');
x(empty)=NaN;
methods=names(3:end); ref=x(:,methods=="RADBLS");
groups=unique(keys(:,1),'stable');
rows=cell(0,15);
for k=1:size(groups,1)
    g=keys(:,1)==groups(k);
    for j=find(methods~="RADBLS")
        v=x(:,j);
        if ~any(g & isfinite(v)),continue;end
        keep=g & isfinite(v) & isfinite(ref);
        n=nnz(keep); dropped=nnz(g & xor(isfinite(v),isfinite(ref)));
        a=v(keep);b=ref(keep);
        if n~=requiredN
            t=NaN;p=NaN;lo=NaN;hi=NaN;df=NaN;flag="requires_30_pairs";
        else
            [t,p,lo,hi,flag]=paired(a,b);df=n-1;
        end
        rows(end+1,:)={groups(k),methods(j),n,dropped,mean(a),mean(b),mean(a-b),t,df,p,stars(p),lo,hi,flag,NaN}; %#ok<AGROW>
    end
end
cols={'Dataset','Method','n_pairs','unmatched','Mean_pct','RADBLS_mean_pct','Method_minus_RADBLS_pp','t','df','p_two_sided','stars','CI95_low','CI95_high','status','p_Holm'};
P=cell2table(rows,'VariableNames',cols);
P.Holm_stars=strings(height(P),1);
if isempty(P),return;end
P.Holm_stars(:)="NA";
for k=1:size(groups,1)
    ix=find(string(P.Dataset)==groups(k) & isfinite(P.p_two_sided));
    if isempty(ix),continue;end
    [pv,order]=sort(P.p_two_sided(ix));
    adj=min(1,cummax(pv(:).*(numel(ix):-1:1)'));
    P.p_Holm(ix(order))=adj;
    for h=1:numel(ix),P.Holm_stars(ix(order(h)))=stars(adj(h));end
end
end

