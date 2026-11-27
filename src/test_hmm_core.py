"""Exact toy checks before training the full dataset."""
from itertools import product
import numpy as np
from hmm_core import HMM, initialize, forward, paired_loglik, expectation, fit


def brute(h, obs):
    total = 0.0
    for path in product(range(len(h.pi)), repeat=len(obs)):
        p = h.pi[path[0]] * h.B[path[0], obs[0]]
        for t in range(1, len(obs)):
            p *= h.A[path[t-1], path[t]] * h.B[path[t], obs[t]]
        total += p
    return total


def main():
    h = HMM(np.array([.6,.4]), np.array([[.7,.3],[.2,.8]]),
            np.array([[.4,.1,.2,.3],[.1,.3,.5,.1]])).validate()
    print('[PASS] Stochastic matrices')
    x = np.array([[0,1,2],[3,2,0],[0,0,1]], dtype=np.uint8)
    expected = np.array([brute(h, row) for row in x])
    np.testing.assert_allclose(np.exp(forward(h, x)), expected, atol=1e-14)
    np.testing.assert_allclose(forward(h, x), np.array([forward(h, row[None,:])[0] for row in x]))
    print('[PASS] Forward algorithm versus exhaustive enumeration; independent windows')
    for centre in range(x.shape[1]):
        alt = x.copy()
        alt[:, centre] = (alt[:, centre]+1)%4
        r, a, d = paired_loglik(h, x, alt, centre)
        np.testing.assert_allclose(r, forward(h, x), atol=1e-12)
        np.testing.assert_allclose(a, forward(h, alt), atol=1e-12)
        np.testing.assert_allclose(d, a-r, atol=1e-12)
    rng = np.random.default_rng(42)
    ref = rng.integers(0,4,(64,201),dtype=np.uint8)
    alt = ref.copy(); alt[:,100] = (alt[:,100]+1)%4
    r,a,d = paired_loglik(h,ref,alt)
    np.testing.assert_allclose(r,forward(h,ref),atol=1e-10,rtol=0)
    np.testing.assert_allclose(a,forward(h,alt),atol=1e-10,rtol=0)
    np.testing.assert_allclose(d,a-r,atol=1e-10,rtol=0)
    print('[PASS] Paired SNV likelihood equals two independent forward passes')
    ll, p, tr, e = expectation(h,x,2)
    # Independently enumerate posterior state paths for expected counts.
    p2=np.zeros_like(p); tr2=np.zeros_like(tr); e2=np.zeros_like(e)
    for obs, likelihood in zip(x, expected):
        for path in product(range(2),repeat=len(obs)):
            w=h.pi[path[0]]*h.B[path[0],obs[0]]
            for t in range(1,len(obs)):
                w*=h.A[path[t-1],path[t]]*h.B[path[t],obs[t]]
            w/=likelihood
            p2[path[0]]+=w
            for t,state in enumerate(path):
                e2[state,obs[t]]+=w
                if t: tr2[path[t-1],state]+=w
    for actual, target in [(p,p2),(tr,tr2),(e,e2)]:
        np.testing.assert_allclose(actual,target,atol=1e-12)
    np.testing.assert_allclose(ll,np.log(expected).sum())
    print('[PASS] Baum–Welch expected counts versus exact posterior enumeration')
    model, history = fit(initialize(4,42),ref,iterations=4,batch_size=16,verbose=False)
    model.validate()
    objectives=np.array([row['objective'] for row in history])
    assert np.all(np.diff(objectives)>=-1e-8)
    print('[PASS] Baum–Welch objective is nondecreasing')
    for bad in [np.array([[4]]),np.array([[0.5]]),np.array([0,1])]:
        try: forward(h,bad)
        except ValueError: pass
        else: raise AssertionError('Invalid input accepted')
    try: paired_loglik(h,ref,ref)
    except ValueError: pass
    else: raise AssertionError('Identical sequence pair accepted')
    print('[PASS] Invalid input rejection')
    print('FINAL STATUS: PASS')


if __name__ == '__main__':
    main()
