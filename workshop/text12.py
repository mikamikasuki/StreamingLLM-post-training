import re,time,random
def decide(text):
    initial=int(re.search(r'Initial assignment (\d+)',text)[1])
    target,rev=initial,0
    for packet in text.splitlines():
        if not packet.startswith('Sensor packet at ') or 'authority is "verified"' not in packet:continue
        seq=int(re.search(r'\brevision is (\d+)',packet)[1])
        expiry=float(re.search(r'expires_ms is (\d+)',packet)[1])
        if seq<=rev or expiry<=float(packet.split()[3]):continue
        if 'type is "withdraw"' in packet:target,rev=None,seq
        if 'type is "assign"' in packet:target,rev=int(re.search(r'\btarget is (\d+)',packet)[1]),seq
    draft,n=re.search(r'Draft v\d+ target (\S+) tokens (\d+)/16',text).groups()
    conflict=target is not None and int(n)>0 and draft!=str(target)
    if 'Pending proposal disposition:' in text:return (5 if conflict else 6),None
    if conflict:return 3,target
    if n=='0':return 0,(initial if target is None else target)
    return (4 if n=='16' else 0),None
class Text:
    def __init__(self,codec,ms,i):
        self.commands,self.tokenize=codec.commands,codec.tokenize
        self.ms,self.rng=ms,random.Random(381450+i)
    def act(self,states):
        t=time.monotonic()
        op,arg=decide(states[0].prompt())
        delay=self.rng.choice(self.ms)
        time.sleep(max(0,delay/1000-(time.monotonic()-t)))
        return [dict(op=op,arg=arg,legal=states[0].legal(),forced=False,baseline='P',injected_target_ms=delay)]
