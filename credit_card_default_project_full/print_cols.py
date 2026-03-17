import pandas as pd
cols = pd.read_excel('dataset.xls').columns.tolist()
with open('cols.txt','w',encoding='utf-8') as f:
    for c in cols:
        f.write(str(c) + '\n')
print('Wrote cols.txt')
