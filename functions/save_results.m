function results = save_results(dataset,experiment,ids,values,names)
if ~isfolder('results'), mkdir('results'); end
results = array2table([ids(:) values],'VariableNames',[{'Split'} names]);
file = sprintf('%s_%s_%02d-%02d.csv',dataset,experiment,ids(1),ids(end));
writetable(results,fullfile('results',file));
disp(array2table([mean(values,1);std(values,0,1)], ...
    'VariableNames',names,'RowNames',{'Mean','SD'}));
end