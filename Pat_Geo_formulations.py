import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import sympy as sy
import scipy.io
import sys
import time
import os
import pwlf
from scipy import sparse
from gurobipy import *

options = {}

"""Creation of the CDF reference curve"""
xg = [0, 0.1, 0.2, 0.5, 0.7, 1]
yg = [0, 0.5*0.1, 1.5*0.2-0.1 ,1.66666666*0.5-0.13333333 , 0.7 + 0.2, 1 ]
my_pwlf = pwlf.PiecewiseLinFit(xg, yg)
my_pwlf.fit_with_breaks(xg)

xt = np.linspace(0,1,1000)
yt = 1 - my_pwlf.predict(xt)

"""Symbolic function for each segment of a piecewise linear model"""
x = sy.Symbol('x')  #defines x as a symbolic variable using the sympy library,
def get_symbolic_eqn(pwlf_, segment_number):
    if pwlf_.degree < 1:
        raise ValueError('Degree must be at least 1')
    if segment_number < 1 or segment_number > pwlf_.n_segments:
        raise ValueError('segment_number not possible')
    # assemble degree = 1 first
    for line in range(segment_number):
        if line == 0:
            my_eqn = pwlf_.beta[0] + (pwlf_.beta[1])*(x-pwlf_.fit_breaks[0])
        else:
            my_eqn += (pwlf_.beta[line+1])*(x-pwlf_.fit_breaks[line])
    # assemble all other degrees
    if pwlf_.degree > 1:
        for k in range(2, pwlf_.degree + 1):
            for line in range(segment_number):
                beta_index = pwlf_.n_segments*(k-1) + line + 1
                my_eqn += (pwlf_.beta[beta_index])*(x-pwlf_.fit_breaks[line])**k
    return my_eqn.simplify()


eqn_list = []
f_list = []
for i in range(my_pwlf.n_segments):
    eqn_list.append(get_symbolic_eqn(my_pwlf, i + 1))
    f_list.append(sy.lambdify(x, eqn_list[-1]))


"""Calculates the derivatives of the symbolic equations and converts into lambdified functions"""
derivative_eqn_list = [sy.diff(eqn, x).simplify() for eqn in eqn_list]
derivative_f_list = [sy.lambdify(x, derivative_eqn) for derivative_eqn in derivative_eqn_list]
derivative_eqn_list

"""Moments function definition"""
def moment(n,psi):
  integral_eqn_list = []
  for i, eqn in enumerate(derivative_eqn_list):
    # Multiply the equation by x
    integrand = eqn * (abs(x-psi)**n)
    # Define the limits of integration for this segment
    lower_limit = my_pwlf.fit_breaks[i]
    upper_limit = my_pwlf.fit_breaks[i + 1]
    # Calculate the definite integral
    integral_segment = sy.integrate(integrand, (x, lower_limit, upper_limit))
    integral_eqn_list.append(integral_segment)
    total_integral = sum(integral_eqn_list)
  return total_integral

"""Raw moments"""
m1 = moment(1,0);
m2 = moment(2,0);
m3 = moment(3,0);
m4 = moment(4,0);
m5 = moment(5,0)
m6 = moment(6,0)
sigma2 = m2-m1**2;
a = (m2-(m1**2))/(m1**2);
b = (m1*m3 - (m2**2))/(m1**4);

"""Parameters"""
psi1 = 0.35
psi2 = 0.5

"""Shifted Moments"""
m11 = moment(1,psi1)
m12 = moment(1,psi2)

"""DVH area"""
threshold = 0.65
areaDVH = 0
for i in range(len(xg) - 1):  
    x1, x2 = xg[i], xg[i+1]  
    if x2 <= threshold:
        continue  
    if x1 < threshold:
        x1 = threshold  
    eqn = get_symbolic_eqn(my_pwlf, i + 1)  
    areaDVH += sy.integrate((1 - eqn), (x, x1, x2))  

#%%
"""Initial geometric setting - synthetic OAR influence matrix """
A = np.array([[0,0,0,0,0],[0,0,0,1,0],[0,0,0,0,0],[1,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,1,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,1],
[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,1,0],[0,0,0,0,0],[1,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,1,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,1],
[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,1,0],[0,0,0,0,0],[1,0,0,0,0],[0,0,0,0,0],[0,0,1,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,1],
[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,1,0],[0,0,0,1,0],[1,0,0,0,0],[0,0,1,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,1],
[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,1,0],[0,0,0,1,0],[1,0,1,0,0],[0,0,0,0,0],[0,0,0,0,1],
[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,1,0],[0,0,1,1,0],[1,0,0,1,1],
[0,0,0,1,0],[0,0,0,1,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,1,0,0,0],[0,1,0,0,0],[0,1,0,0,0],[0,1,0,0,0],[0,1,0,0,0],[0,1,0,0,0],[0,1,0,0,0],[0,1,1,0,1],
[0,1,0,1,0],[1,1,0,1,0],[0,1,0,1,0],[0,1,0,1,0],[0,1,0,0,0],[0,1,0,0,0],[0,1,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,1],
[0,0,1,0,0],[0,0,0,0,0],[0,0,0,0,0],[1,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,1,0]])

# Display basic information
print("Matrix A loaded successfully.")
print("Dimensions of matrix A:", A.shape)

#%%
"""
Moment-Based DVH Model with Dose Constraints (voxel-based model)
Solver: Gurobi
"""

# NOTE: Gurobi credentials should be set via environment variables
# or a local license file, not hard-coded.

###Model 1
env = Env(params=options)

start_time = time.time()

N = 100         # number of intervals
m = A.shape[1]  # total of beamlets
n = A.shape[0]  # number of voxels
mu1 = m1
mu2 = m2
mu3 = m3
mu11 = m11
mu12 = m12
xopt = []
yopt = []
model = Model(env = env)
model.setParam('OutputFlag', 0)

# variables
f = model.addVars(N, name='f')
z = model.addVars(n, N, vtype=GRB.BINARY, name="z")  
w = model.addVars(m, vtype=GRB.CONTINUOUS, lb=0, name="w") 
d = model.addVars(n, vtype=GRB.CONTINUOUS,lb=0, name="d")  
dtilda = model.addVars(n, vtype=GRB.CONTINUOUS, lb=0, name="dtilda")
ftilda = model.addVars(N, vtype=GRB.CONTINUOUS, lb=0, name="ftilda")
ztilda = model.addVars(n, N, vtype=GRB.BINARY, name="ztilda")

# Raw Moment Constraints
model.addConstr(quicksum(ftilda[j] for j in range(N)) == 1, name = 'm0')
model.addConstr(quicksum(((j-1)/N)*ftilda[j] for j in range(N)) == mu1, name = 'm1')
model.addConstr(quicksum((((j-1)/N)**2)*ftilda[j] for j in range(N)) <= mu2, name = 'm2')

# Shifted moment constraints
model.addConstr(quicksum(abs(((j-1)/N)-psi1)*ftilda[j] for j in range(N)) <= mu11, name = 'm11')
model.addConstr(quicksum(abs(((j-1)/N)-psi2)*ftilda[j] for j in range(N)) <= mu12, name = 'm12')

# Dose constraints
model.addConstrs((quicksum(A[i][k] * w[k] for k in range(m)) == d[i] for i in range(n)), name="dose_const_{i}") 
model.addConstrs((((j)/N) * z[i,j] <= d[i] for j in range(N) for i in range(n)), name=f"dose interval_lower bound") 
model.addConstrs((d[i] <= ((j+1)/N) * z[i,j] + (1-z[i,j]) for j in range(N) for i in range(n)), name=f"dose interval_upper bound") 
model.addConstrs((((j)/N) * ztilda[i,j] <= dtilda[i] for j in range(N) for i in range(n)), name=f"dose interval_lower bound_tilda") 
model.addConstrs((dtilda[i] <= ((j+1)/N) * ztilda[i,j] + (1-ztilda[i,j]) for j in range(N) for i in range(n)), name=f"dose interval_upper bound_tilda") 
model.addConstrs(quicksum(z[i,j] for j in range(N)) == 1 for i in range(n))
model.addConstrs(quicksum(ztilda[i,j] for j in range(N)) == 1 for i in range(n))

model.addConstrs((f[j]*n  == quicksum(z[i, j] for i in range(n)) for j in range(N)), f"Constr_f")
model.addConstrs((ftilda[j]*n  == quicksum(ztilda[i, j] for i in range(n)) for j in range(N)), f"Constr_f")
model.addConstrs((dtilda[i] >= d[i] for i in range(n)), f"dose bound")

model.update()

Nt = 100
taus3 = []
CDFos3 = []
CDFus3 = []
DVHos3 = []
for taui in range(Nt):
    tau = float(taui/Nt)
    taus3.append(tau)

    model.setObjective(quicksum(f[j] for j in range(round(N*tau))))
    model.optimize()
    if model.status == GRB.OPTIMAL:
       CDFos3.append(model.objval)
       DVHos3.append(1 - model.objval)
       
end_time = time.time()
elapsed_time_sec = (end_time - start_time)
print(f'time for d-approach: {elapsed_time_sec}')

#%%
"""
Moment-Based DVH Model with Dose Constraints (frequency-based model)
Solver: Gurobi
"""

# NOTE: Gurobi credentials should be set via environment variables
# or a local license file, not hard-coded.

###Model 2

env = Env(params=options)

start_time = time.time()

N = 100         # number of intervals
m = A.shape[1]  # total of beamlets
n = A.shape[0]  # number of voxels
mu1 = m1
mu2 = m2
mu3 = m3
mu11 = m11
mu12 = m12
xopt = []
yopt = []
model = Model(env = env)
model.setParam('OutputFlag', 0)

# Variables
f = model.addVars(N, name='f')
z = model.addVars(n, N, vtype=GRB.BINARY, name="z")   
w = model.addVars(m, vtype=GRB.CONTINUOUS, lb=0, name="w") 
d = model.addVars(n, vtype=GRB.CONTINUOUS,lb=0, name="d")
ftilda = model.addVars(N, vtype=GRB.CONTINUOUS, lb=0, name="ftilda")
ztilda = model.addVars(n, N, vtype=GRB.BINARY, lb=0, name="ztilda")

# Raw Moment Constraints
model.addConstr(quicksum(ftilda[j] for j in range(N)) == 1, name = 'm0')
model.addConstr(quicksum(((j-1)/N)*ftilda[j] for j in range(N)) == mu1 + (1/(N)), name = 'm1')
model.addConstr(quicksum((((j-1)/N)**2)*ftilda[j] for j in range(N)) <= mu2, name = 'm2')

# Shifted moment constraints
model.addConstr(quicksum(abs(((j-1)/N)-psi1)*ftilda[j] for j in range(N)) <= mu11, name = 'm11')
model.addConstr(quicksum(abs(((j-1)/N)-psi2)*ftilda[j] for j in range(N)) <= mu12, name = 'm12')

# Dose constraints
model.addConstrs((quicksum(A[i][k] * w[k] for k in range(m)) == d[i] for i in range(n)), name="dose_const_{i}")
model.addConstrs((((j)/N) * z[i,j] <= d[i] for j in range(N) for i in range(n)), name=f"dose interval_lower bound")
model.addConstrs((d[i] <= ((j+1)/N) * z[i,j] + (1-z[i,j]) for j in range(N) for i in range(n)), name=f"dose interval_upper bound")
model.addConstrs(quicksum(z[i,j] for j in range(N)) == 1 for i in range(n))


model.addConstrs((f[j]*n  == quicksum(z[i, j] for i in range(n)) for j in range(N)), f"Constr_f")
fsum = []
ftildasum = []
fsum.append(f[0])
ftildasum.append(ftilda[0])
for i in range(1, N):
        fsum.append(fsum[i-1] + f[i])
        ftildasum.append(ftildasum[i-1]+ftilda[i])
model.addConstrs( (fsum[i] >=  ftildasum[i] for i in range(N)) , f"Constr_fftilda")

model.update()

Nt = 100
taus4 = []
CDFos4 = []
DVHos4 = []
d_inv = None
for taui in range(Nt):
    tau = float(taui/Nt)
    taus4.append(tau)
    sys.stdout.write(f"\rIteration {taui+1}/{Nt}: Optimizing for tau = {tau:.4f} (MINIMIZE)")
    sys.stdout.flush()
    model.setObjective(quicksum(f[j] for j in range(round(N*tau))))
    model.optimize()
    if model.status == GRB.OPTIMAL:
       CDFos4.append(model.objval)
       DVHos4.append(1 - model.objval)
       
end_time = time.time()
elapsed_time_sec = (end_time - start_time)
print(f'time for f-approach: {elapsed_time_sec}')
