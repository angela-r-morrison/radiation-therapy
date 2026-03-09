import numpy as np
import matplotlib.pyplot as plt
import sympy as sy
import sys
import pwlf
from gurobipy import *
from timeit import default_timer as timer
from scipy.optimize import brentq

#---------------------------------------------------
# Reference DVH specification and piecewise-linear fit
#---------------------------------------------------

# Reference DVH points
X_DVH = [0, 0.1, 0.2, 0.5, 0.7, 1]
Y_DVH = [0, 0.5*0.1, 1.5*0.2-0.1 ,1.66666666*0.5-0.13333333 , 0.7 + 0.2, 1 ]
# Piecewise linear fit
DVH = pwlf.PiecewiseLinFit(X_DVH, Y_DVH)
DVH.fit_with_breaks(X_DVH)
x = sy.Symbol("x")

#---------------------------------------------------
# Symbolic representation of DVH and its derivative
#---------------------------------------------------
def get_symbolic_eqn(pwlf_, segment_number):
	if pwlf_.degree < 1:
		raise ValueError("Degree must be at least 1")
	if segment_number < 1 or segment_number > pwlf_.n_segments:
		raise ValueError("Invalid segment_number")

	for line in range(segment_number):
		if line == 0:
			eqn = pwlf_.beta[0] + pwlf_.beta[1] * (x - pwlf_.fit_breaks[0])
		else:
			eqn += pwlf_.beta[line + 1] * (x - pwlf_.fit_breaks[line])

	return eqn

eqn_list = []
f_list = []
for i in range(DVH.n_segments):
	eqn_list.append(get_symbolic_eqn(DVH, i + 1))
	f_list.append(sy.lambdify(x, eqn_list[-1]))

#---------------------------------------------------
# Reference DVH discretization
#---------------------------------------------------

N = 100
x_values = np.linspace(0, 1, N + 1)
reference_values = []
for i in range(N):
	for j in range(len(DVH.fit_breaks) - 1):
		if x_values[i] >= DVH.fit_breaks[j] and x_values[i] <= DVH.fit_breaks[j + 1]:
			reference_values.append(f_list[j](x_values[i]))
			break;

#---------------------------------------------------
# Moments from the derivative of DVH
#---------------------------------------------------
derivative_eqn_list = [sy.diff(eqn, x).simplify() for eqn in eqn_list]
derivative_f_list = [sy.lambdify(x, derivative_eqn) for derivative_eqn in derivative_eqn_list]

def moment(n,psi):
	integral_eqn_list = []
	for i, eqn in enumerate(derivative_eqn_list):
		integrand = eqn * (abs(x-psi)**n)
		lower_limit = DVH.fit_breaks[i]
		upper_limit = DVH.fit_breaks[i + 1]
		integral_segment = sy.integrate(integrand, (x, lower_limit, upper_limit))
		integral_eqn_list.append(integral_segment)
		total_integral = sum(integral_eqn_list)

	return total_integral

# Raw moments around 0
mu1 = moment(1,0)
mu2 = moment(2,0)
mu3 = moment(3,0)
mu4 = moment(4,0)

# Shifted first moments
psi1=0.35
psi2=0.5
mu11=moment(1,psi1)
mu12 = moment(1,psi2)

#---------------------------------------------------
# Adding patient geometry
#---------------------------------------------------

#Dose Deposition Matrix FOR TESTING
A = np.array([[0,0,0,0,0], [0,0,0,0,0], [0,0,0,0,0], [1,0,0,0,0], [0,0,0,0,0], [0,0,0,0,0], [0,0,0,0,0],[0,0,1,0,0],
	[0,0,0,0,0], [0,0,0,0,0], [0,0,0,0,0], [0,0,0,0,0], [0,0,0,0,0], [0,0,0,0,1], [0,0,0,0,0],
	[0,0,0,0,0], [0,0,0,0,0], [0,0,0,0,0], [0,0,0,0,0], [1,0,0,0,0], [0,0,0,0,0], [0,0,0,0,0],[0,0,1,0,0],
	[0,0,0,0,0], [0,0,0,0,0], [0,0,0,0,0], [0,0,0,0,0], [0,0,0,0,1], [0,0,0,0,0], [0,0,0,0,0],
	[0,0,0,1,0], [0,0,0,1,0], [0,0,0,0,0], [0,0,0,0,0], [0,0,0,0,0], [1,0,0,0,0], [0,0,0,0,0],[0,0,1,0,0],
	[0,0,0,0,0], [0,0,0,0,0], [0,0,0,0,0], [0,0,0,0,1], [0,0,0,0,0], [0,0,0,0,0], [0,0,0,0,0],
	[0,0,0,0,0], [0,0,0,1,0], [0,0,0,1,0], [0,0,0,1,0], [0,0,0,0,0], [0,0,0,0,0], [1,0,0,0,0],[0,0,1,0,0],
	[0,0,0,0,0], [0,0,0,0,0], [0,0,0,0,1], [0,0,0,0,0], [0,0,0,0,0], [0,0,0,0,0], [0,0,0,0,0],
	[0,0,0,0,0], [0,0,0,0,0], [0,0,0,0,0], [0,0,0,0,0], [0,0,0,1,0], [0,0,0,1,0], [0,0,0,1,0],[1,0,1,0,0],
	[0,0,0,0,0], [0,0,0,0,1], [0,0,0,0,0], [0,0,0,0,0], [0,0,0,0,0], [0,0,0,0,0], [0,0,0,0,0],
	[0,0,0,0,0], [0,0,0,0,0], [0,0,0,0,0], [0,0,0,0,0], [0,0,0,0,0], [0,0,0,0,0], [0,0,0,1,0],[0,0,1,1,0],
	[1,0,0,1,1], [0,0,0,0,0], [0,0,0,0,0], [0,0,0,0,0], [0,0,0,0,0], [0,0,0,0,0], [0,0,0,0,0],
	[0,1,0,0,0], [0,1,0,0,0], [0,1,0,0,0], [0,1,0,0,0], [0,1,0,0,0], [0,1,0,0,0], [0,1,0,0,0],[0,1,1,0,1],
	[0,1,0,0,0], [1,1,0,1,0], [0,1,0,1,0], [0,1,0,1,0], [0,1,0,0,0], [0,1,0,0,0], [0,1,0,0,0],
	[0,0,0,0,0], [0,0,0,0,0], [0,0,0,0,0], [0,0,0,0,0], [0,0,0,0,0], [0,0,0,0,0], [0,0,0,0,1],[0,0,1,0,0],
	[0,0,0,0,0], [0,0,0,0,0], [1,0,0,0,0], [0,0,0,0,0], [0,0,0,1,0], [0,0,0,1,0], [0,0,0,1,0]
])

#---------------------------------------------------
# Model helper functions
#---------------------------------------------------

def add_raw_moment_constraints(model, ftilda):
	model.addConstr(quicksum(ftilda[j] for j in range(N)) == 1, name="m0")
	model.addConstr(quicksum(((j - 1) / N) * ftilda[j] for j in range(N)) == mu1, name="m1")
	model.addConstr(quicksum((((j - 1) / N) ** 2) * ftilda[j] for j in range(N)) <= mu2, name="m2")

def add_shifted_moment_constraints(model, ftilda):
	model.addConstr(quicksum(abs(((j - 1) / N) - psi1) * ftilda[j] for j in range(N)) <= (mu11), name="m11")
	model.addConstr(quicksum(abs(((j - 1) / N) - psi2) * ftilda[j] for j in range(N)) <= (mu12), name="m12")

def add_dose_constraints(model):
	model.addConstrs((quicksum(A[i][k] * w[k] for k in range(m)) == d[i] for i in range(n)),name="dose_const_{i}")
	model.addConstrs((((j) / N) * z[i, j] <= d[i] for j in range(N) for i in range(n)),name=f"dose interval_lower bound")
	model.addConstrs((d[i] <= ((j + 1) / N) * z[i, j] + (1 - z[i, j]) for j in range(N) for i in range(n)),name=f"dose interval_upper bound")
	model.addConstrs(quicksum(z[i, j] for j in range(N)) == 1 for i in range(n))
	model.addConstrs((f[j] * n == quicksum(z[i, j] for i in range(n)) for j in range(N)), f"Constr_f")


m = A.shape[1] # total of beamlets
n = A.shape[0] # number of voxels
model = Model()

model.params.outputflag=0
model.setParam('OutputFlag', 0)

#---------------------------------------------------
# Variables
#---------------------------------------------------

f = model.addVars(N, name="f")
z = model.addVars(n, N, vtype=GRB.BINARY, name="z")
w = model.addVars(m, vtype=GRB.CONTINUOUS, lb=0, name="w")
d = model.addVars(n, vtype=GRB.CONTINUOUS,lb=0, name="d")
ftilda = model.addVars(N, vtype=GRB.CONTINUOUS, lb=0, name="ftilda")

#---------------------------------------------------
# Constraints
#---------------------------------------------------

add_raw_moment_constraints(model, ftilda)
add_shifted_moment_constraints(model, ftilda)
add_dose_constraints(model)

fsum = []
ftildasum = []
fsum.append(f[0])
ftildasum.append(ftilda[0])
for i in range(1, N):
	fsum.append(fsum[i-1] + f[i])
	ftildasum.append(ftildasum[i-1]+ftilda[i])

model.addConstrs( (fsum[i] >= ftildasum[i] for i in range(N)) , f"Constr_ftilda")

dose2 = []
DVH_U2 = []
start = timer()
for taui in range(Nt+1):
	tau = float(taui/Nt)
	dose2.append(tau)
	sys.stdout.write(f"\rIteration {taui+1}/{Nt}: Optimizing for tau = {tau:.4f} (MINIMIZE)")
	sys.stdout.flush()
	model.setObjective(quicksum(f[j] for j in range(round(N*tau))))
	model.optimize()

	if model.status == GRB.OPTIMAL:
		DVH_U2.append(1 - model.objval)

#---------------------------------------------------
# Adding Mean tail constraint
#---------------------------------------------------

def dvhArea(dose_thr):
	""" Calculating the area under the DVH curve"""
	a = max(dose_thr, X_DVH[4])
	areadvh = 0
	if a<X_DVH[5]:
		areadvh = areadvh + sy.integrate((1-eqn_list[4]), (x, a,X_DVH[5]))
	a = max(dose_thr, X_DVH[3])
	if a<X_DVH[4]:
		areadvh = areadvh + sy.integrate((1-eqn_list[3]), (x,a,X_DVH[4]))
	a = max(dose_thr, X_DVH[2])
	if a<X_DVH[3]:
		areadvh = areadvh + sy.integrate((1-eqn_list[2]), (x, a,X_DVH[3]))
	a = max(dose_thr, X_DVH[1])
	if a<X_DVH[2]:
		areadvh = areadvh + sy.integrate((1-eqn_list[1]), (x,a,X_DVH[2]))
	a = max(dose_thr, X_DVH[0])
	if a<X_DVH[1]:
		areadvh = areadvh + sy.integrate((1-eqn_list[0]), (x, a,X_DVH[1]))

	return areadvh

def func_to_solve(x):
	return DVH.predict([x])[0] - (1-tail)



areaDVH = dvhArea(0.7)
model = Model()
model.params.outputflag = 0
model.setParam('OutputFlag', 0)

#---------------------------------------------------
# Variables
#---------------------------------------------------

f = model.addVars(N, name="f")
z = model.addVars(n, N, vtype=GRB.BINARY, name="z")

w = model.addVars(m, vtype=GRB.CONTINUOUS, lb=0, name="w")
d = model.addVars(n, vtype=GRB.CONTINUOUS,lb=0, name="d")
ftilda = model.addVars(N, vtype=GRB.CONTINUOUS, lb=0, name="ftilda")
dtilda = model.addVars(n,vtype=GRB.CONTINUOUS, lb =0, name = "dtilda")

#---------------------------------------------------
# Constraints
#---------------------------------------------------

add_raw_moment_constraints(model, ftilda)
add_shifted_moment_constraints(model, ftilda)
add_dose_constraints(model)

# Mean tail constraints
model.addConstrs((dtilda[i]>=0 for i in range(n)),name = "dtilda")
model.addConstrs((dtilda[i]>=(d[i]-0.7) for i in range(n)),name = "dtilda" )
model.addConstr((quicksum(dtilda[i] for i in range(n)) <= areaDVH*(n)) , name = "mean_tail")

fsum = []
ftildasum = []
fsum.append(f[0])
ftildasum.append(ftilda[0])
for i in range(1, N):
	fsum.append(fsum[i-1] + f[i])
	ftildasum.append(ftildasum[i-1]+ftilda[i])

model.addConstrs( (fsum[i] >= ftildasum[i] for i in range(N)) , f"Constr_ftilda")

dose3 = []
DVH_U3 = []
start = timer()
for taui in range(Nt+1):
	tau = float(taui/Nt)
	dose3.append(tau)
	sys.stdout.write(f"\rIteration {taui+1}/{Nt}: Optimizing for tau = {tau:.4f} (MINIMIZE)")
	sys.stdout.flush()
	model.setObjective(quicksum(f[j] for j in range(round(N*tau))))
	model.optimize()
	if model.status == GRB.OPTIMAL:
		DVH_U3.append(1 - model.objval)


#---------------------------------------------------
# Adding CVaR
#---------------------------------------------------

tail = 0.1
x_solution = brentq(func_to_solve, 0, 1)
areaDVH = dvhArea(x_solution)
model = Model()
model.params.outputflag = 0
model.setParam('OutputFlag',0)

#---------------------------------------------------
# Variables
#---------------------------------------------------

f = model.addVars(N, name = "f")
z = model.addVars(n, N, vtype=GRB.BINARY, name="z")
w = model.addVars(m, vtype=GRB.CONTINUOUS, lb=0, name="w")
d = model.addVars(n, vtype=GRB.CONTINUOUS,lb=0, name="d")
dplus = model.addVars(n,vtype=GRB.CONTINUOUS, lb =0, name = "dplus")
ftilda = model.addVars(N, vtype=GRB.CONTINUOUS, lb=0, name="ftilda")
t = model.addVar(lb=0, ub=1, name="dose_threshold")

#---------------------------------------------------
# Constraints
#---------------------------------------------------

add_raw_moment_constraints(model, ftilda)
add_shifted_moment_constraints(model, ftilda)
add_dose_constraints(model)

# CVaR constraints
model.addConstrs((dplus[i]>=0 for i in range(n)),name = "dplus")
model.addConstrs((dplus[i]>=(d[i]-t) for i in range(n)),name = "dplus" )
model.addConstr((quicksum(dplus[i] for i in range(n)) + (t * 0.1*n) <= (areaDVH*n+0.1*n*x_solution) ), name ="CVar")

fsum = []
ftildasum = []
fsum.append(f[0])
ftildasum.append(ftilda[0])

for i in range(1, N):
	fsum.append(fsum[i-1] + f[i])
	ftildasum.append(ftildasum[i-1]+ftilda[i])

model.addConstrs( (fsum[i] >= ftildasum[i] for i in range(N)) , f"Constr_fftilda")

dose4 = []
DVH_U4 = []
start = timer()
for taui in range(Nt+1):
	tau = float(taui/Nt)
	dose4.append(tau)
	sys.stdout.write(f"\rIteration {taui+1}/{Nt}: Optimizing for tau = {tau:.4f} (MINIMIZE)")
	sys.stdout.flush()
	model.setObjective(quicksum(f[j] for j in range(round(N*tau))))
	model.optimize()
	if model.status == GRB.OPTIMAL:
		DVH_U4.append(1 - model.objVal)
end = timer()
print(f"\nTotal time: {end - start:.2f} seconds")
