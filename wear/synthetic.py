"""Independent synthetic truth. Does not import the inversion kernel."""
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve

SCENARIOS = (
    "central_up", "central_down", "balanced", "parallel_pair", "sequential_paths",
    "material", "old_low", "young_high", "patch", "replacement", "heterogeneous",
    "erosion", "missing_noisy", "curved_datum",
)
ROLE_SEED = {"dev": 41040, "cal": 42040, "test": 43040}
NX, NY = 25, 17
X = (np.arange(125)+.5)*2/125-1
V = (np.arange(85)+.5)/85
XX, VV = np.meshgrid(X, V)
ANCHOR_X = np.array([-1.05, 1.05, -1.05, 1.05, -1.05, 1.05])
ANCHOR_V = np.array([.05,.05,.5,.5,.95,.95])


def contact_response(lane, direction, shift, width, pressure):
    """Convolve a Laplace landing distribution with a compact skewed pressure-slip footprint."""
    xnodes = (np.arange(len(X))-len(X)//2)*2/len(X)
    ynodes = (np.arange(len(V))-len(V)//2)/len(V)
    fx, fy = np.meshgrid(xnodes, ynodes)
    lane_mu = 0 if lane == 0 else .48
    broad = .218 if lane == 0 else .106
    density_x = sum(np.exp(-np.abs(X-mu-shift)/(broad*width))
                    for mu in [-lane_mu, lane_mu])
    center = .63 if direction == 0 else .39
    density_y = 1/(1+np.exp(np.clip((np.abs(V-center)-.10)/(.043*width),-60,60)))
    arrival = np.outer(density_y, density_x)
    ellipse = (fx/.152)**2 + (fy/.13)**2
    shoe = np.maximum(1-ellipse, 0)**1.3 * (1+(1 if direction == 0 else -1)*1.8*fy)
    heel = .29*np.maximum(1-((fx+.035)/.10)**2-((fy+.095)/.07)**2, 0)
    field = np.maximum(fftconvolve(arrival, shoe+heel, mode="same"), 0)
    field /= field.mean()
    return pressure * field


def cell_average(high):
    return high.reshape(NY, 5, NX, 5).mean(axis=(1, 3))


def simulate(role, scenario, index):
    streams = np.random.SeedSequence([ROLE_SEED[role], scenario, index]).spawn(3)
    rng, noise, aux = [np.random.default_rng(s) for s in streams]
    name = SCENARIOS[scenario]
    age = rng.uniform(95,230)
    rate = rng.uniform(28,95)
    if name == "old_low":
        age, rate = rng.uniform(230,370), rng.uniform(14,30)
    if name == "young_high":
        age, rate = rng.uniform(35,65), rng.uniform(130,280)
    q = rng.uniform(.22,.78)
    if name == "central_up":
        q = rng.uniform(.69,.88)
    if name == "central_down":
        q = rng.uniform(.12,.31)
    if name == "balanced":
        q = rng.uniform(.43,.57)
    lane = rng.uniform(.02,.26) if scenario not in [3,4] else rng.uniform(.76,.96)
    wear = rng.lognormal(np.log(.35),.19)  # mm mean depth per million passages
    if name == "material":
        wear *= rng.choice([.48, 1.85])
    nominal = wear * rate * age * 365.25 / 1e6
    drift = rng.normal(0,.045)
    gain_up = rng.lognormal(-.5*.13**2,.13)
    gain_down = rng.lognormal(-.5*.13**2,.13)
    width = rng.uniform(.83,1.18)
    field, traffic_field, observed, anchors, initial = [], [], [], [], []
    anomaly_step = 2 if name in ["patch","replacement","heterogeneous"] else -1
    patch = ((XX > -.22) & (XX < .27) & (VV > .44) & (VV < .78))
    for j in range(6):
        shift = rng.normal(0,.031)
        pressure = rng.lognormal(-.5*.07**2,.07)
        up_fraction = np.clip(q+(j-2.5)*drift/3,.02,.98)
        # Direction/lanes are not exactly separable and relative gains vary by direction.
        mixture = np.array([(1-lane)*up_fraction*gain_up,
                            (1-lane)*(1-up_fraction)*gain_down,
                            lane*up_fraction*gain_up, lane*(1-up_fraction)*gain_down])
        traffic = nominal * sum(w*contact_response(i//2, i%2, shift, width, pressure)
                                for i,w in enumerate(mixture))
        environmental = rng.uniform(.008,.05) * np.exp(-VV/.08)
        if name == "erosion":
            environmental += .32*np.exp(-VV/.16)+.055*(2*XX**2+np.sin(5*XX)**2)
        depth = traffic+environmental
        if j == anomaly_step:
            if name == "patch":
                depth = depth * (1-.90*patch)
            elif name == "replacement":
                depth = depth * .23
            else:
                depth = depth * (1-.79*np.exp(-((XX-.05)/.28)**4-((VV-.62)/.21)**4))
        datum_coeff = rng.normal([.04,0,0],[.13,.10,.13])
        datum = datum_coeff[0]+datum_coeff[1]*XX+datum_coeff[2]*(2*VV-1)
        if name == "curved_datum":
            datum += rng.choice([-1,1])*.31*(1-XX**2)*np.sin(np.pi*VV)
        # Noise correlation and missingness differ from the inverse's working likelihood.
        sd = .12 if name != "missing_noisy" else .25
        correlated = gaussian_filter(noise.normal(size=(NY,NX)), (1.4,2.0))
        correlated *= sd*.72 / max(correlated.std(),1e-8)
        independent = noise.normal(0,sd*.7,(NY,NX))
        raw = cell_average(depth+datum)+correlated+independent
        missing = .025 if name != "missing_noisy" else .23
        raw[noise.random(raw.shape)<missing] = np.nan
        if name == "missing_noisy":
            raw[2:7,8:14] = np.nan
        anchor = (datum_coeff[0]+datum_coeff[1]*ANCHOR_X
                  +datum_coeff[2]*(2*ANCHOR_V-1)+noise.normal(0,sd*.65,6))
        traffic_field.append(cell_average(traffic))
        field.append(cell_average(depth))
        initial.append(-cell_average(datum))
        observed.append(raw)
        anchors.append(anchor)
    meta = dict(case=f"{role}-{scenario:02d}-{index:02d}", scenario=name, age=age,
                rate=rate, q=q, lane=lane, wear=wear, nominal=nominal, repair_step=anomaly_step,
                log_rate_aux=np.log(rate)+aux.normal(0,.27),
                log_wear_aux=np.log(wear)+aux.normal(0,.23),
                log_age_aux=np.log(age)+aux.normal(0,.30), sigma=sd,
                maximum_parallel=2 if name == "parallel_pair" else 1)
    return dict(meta=meta, depth=np.asarray(field), traffic=np.asarray(traffic_field), raw=np.asarray(observed),
                anchors=np.asarray(anchors), initial=np.asarray(initial))
