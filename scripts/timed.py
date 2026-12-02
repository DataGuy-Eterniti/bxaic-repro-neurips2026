import sys,subprocess,time,resource
t=time.time(); rc=subprocess.call(sys.argv[1:]); w=time.time()-t
r=resource.getrusage(resource.RUSAGE_CHILDREN)
print(f"\n[timed] exit={rc} wall_s={w:.1f} user_s={r.ru_utime:.1f} sys_s={r.ru_stime:.1f} peak_rss_MB={r.ru_maxrss/1024:.0f}")
sys.exit(rc)
