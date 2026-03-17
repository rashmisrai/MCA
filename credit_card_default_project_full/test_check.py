import os
p='test_report.pdf'
if os.path.exists(p):
    print('exists')
    print(os.path.getsize(p))
else:
    print('missing')
