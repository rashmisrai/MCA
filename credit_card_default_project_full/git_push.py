import subprocess, sys

def run(cmd):
    print(f"$ {' '.join(cmd)}")
    p = subprocess.run(cmd, capture_output=True, text=True)
    print('returncode=', p.returncode)
    if p.stdout:
        print('--- stdout ---')
        print(p.stdout)
    if p.stderr:
        print('--- stderr ---')
        print(p.stderr)
    return p

# 1. status
s = run(['git','status','--porcelain'])
# 2. add all
a = run(['git','add','-A'])
# 3. commit if there are staged changes
if s.stdout.strip():
    msg = 'UI: pink/black/blue theme, advanced inputs, PDF improvements; add pdf_test.py and install kaleido'
    c = run(['git','commit','-m', msg])
else:
    print('No changes to commit')
# 4. remotes
r = run(['git','remote','-v'])
# 5. current branch
b = run(['git','rev-parse','--abbrev-ref','HEAD'])
branch = b.stdout.strip() if b.returncode==0 else 'HEAD'
# 6. push
if r.stdout.strip():
    p = run(['git','push','origin', branch])
    if p.returncode!=0:
        print('Push failed; you may need to set remote URL or authenticate.')
else:
    print('No remote configured. To add a remote and push, run:')
    print("git remote add origin <your-repo-url>")
    print(f"git push -u origin {branch}")
