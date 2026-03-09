
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import sympy as sy
import scipy.io
import sys
import pwlf
from gurobipy import *

"""Creation of the CDF reference curve"""

"""
The purpose of this code is to model data with different linear segments and make predictions based on that model.
This code performs a piecewise linear fit using the pwlf (Piecewise Linear Fit) library. It fits a piecewise linear model to a set of data points,
defined by the xg and yg arrays. The PiecewiseLinFit object is created, and the fit_with_breaks(xg) method is used to find the breaks or segment boundaries
for the piecewise model. After fitting, the predict(0.1) method predicts the value of y at x = 0.1 based on the fitted model.
"""

xg = [0, 0.1, 0.2, 0.5, 0.7, 1]
yg = [0, 0.5*0.1, 1.5*0.2-0.1 ,1.66666666*0.5-0.13333333 , 0.7 + 0.2, 1 ]
my_pwlf = pwlf.PiecewiseLinFit(xg, yg)

my_pwlf.fit_with_breaks(xg)

"""
This code defines a symbolic function for each segment of a piecewise linear (or higher-degree) model,
based on the breakpoints (fit_breaks) and the coefficients (beta) of the model. It stores both the symbolic
equations (eqn_list) and the corresponding lambdified functions (f_list) for numerical evaluation.
"""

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
    # print('Equation number: ', i + 1)
    # print(eqn_list[-1])
    f_list.append(sy.lambdify(x, eqn_list[-1]))

"""
calculates the derivatives of the symbolic equations stored in eqn_list and
then converts those derivatives into lambdified functions for numerical evaluation.
"""
derivative_eqn_list = [sy.diff(eqn, x).simplify() for eqn in eqn_list]
derivative_f_list = [sy.lambdify(x, derivative_eqn) for derivative_eqn in derivative_eqn_list]

derivative_eqn_list

"""Moments function definition"""

def moment(n,psi):
  integral_eqn_list = []
  for i, eqn in enumerate(derivative_eqn_list):
    # Multiply the equation by x
    integrand = eqn * (abs(x-psi)**n)
    lower_limit = my_pwlf.fit_breaks[i]
    upper_limit = my_pwlf.fit_breaks[i + 1]

    # Calculate the definite integral
    integral_segment = sy.integrate(integrand, (x, lower_limit, upper_limit))
    integral_eqn_list.append(integral_segment)
    total_integral = sum(integral_eqn_list)
  return total_integral


xt = np.linspace(0,1,1000)
yt = 1 - my_pwlf.predict(xt)

"""Raw moments"""

m1 = moment(1,0);
m2 = moment(2,0);

"""CDF bounds (using the left-hand side point (i-1)) and considering the first and second raw moments (with inequality)"""

N = 20
mu1 = m1
mu2 = m2
mu11 = m11
mu12 = m12
xopt = []
yopt = []
m = Model()
m.params.outputflag=0
m.setParam('OutputFlag', 0)

f = m.addVars(N, name='f')

m.addConstr(quicksum(f[i] for i in range(N)) == 1, name = 'm0')
m.addConstr(quicksum(((i-1)/N)*f[i] for i in range(N)) == mu1, name = 'm1')
m.addConstr(quicksum((((i-1)/N)**2)*f[i] for i in range(N)) <= mu2, name = 'm2')


Nt = 20
taus6 = []
CDFos6 = []
CDFus6 = []
DVHos6 = []
for taui in range(Nt):
    tau = float(taui/Nt)
    taus6.append(tau)

    sys.stdout.write(f"\rIteration {taui+1}/{Nt}: Optimizing for tau = {tau:.4f} (MAXIMIZE)")
    sys.stdout.flush()
    m.setObjective(1 - quicksum(f[i] for i in range(int(N*tau))), GRB.MAXIMIZE)
    m.optimize()
    if m.status == GRB.OPTIMAL:
        CDFos6.append(m.objval)
        DVHos6.append(m.objval)

    sys.stdout.write(f"\rIteration {taui+1}/{Nt}: Optimizing for tau = {tau:.4f} (MINIMIZE)")
    sys.stdout.flush()
    m.setObjective(1 - quicksum(f[i] for i in range(int(N*tau))), GRB.MINIMIZE)
    m.optimize()
    if m.status == GRB.OPTIMAL:
        CDFus6.append(m.objval)


"""CDF bounds (using the right-hand side point (i) and considering the first and second raw moments (with inequalities)"""

N = 20
mu1 = m1
mu2 = m2
mu11 = m11
mu12 = m12
xopt = []
yopt = []
m = Model()
m.params.outputflag=0
m.setParam('OutputFlag', 0)

f = m.addVars(N, name='f')

m.addConstr(quicksum(f[i] for i in range(N)) == 1, name = 'm0')
m.addConstr(quicksum(((i)/N)*f[i] for i in range(N)) <= mu1 + (1/N), name = 'm1_low')
# m.addConstr(quicksum(((i)/N)*f[i] for i in range(N)) >= mu1 - (1/N), name = 'm1')
m.addConstr(quicksum(((i)/N)*f[i] for i in range(N)) >= mu1, name = 'm1_up')
m.addConstr(quicksum((((i)/N)**2)*f[i] for i in range(N)) <= mu2*N*N, name = 'm2')


Nt = 20
taus7 = []
CDFos7 = []
CDFus7 = []
DVHus7 = []
for taui in range(Nt):
    tau = float(taui/Nt)
    taus7.append(tau)
    m.setObjective(1 - quicksum(f[i] for i in range(int(N*tau))), GRB.MAXIMIZE)
    m.optimize()
    if m.status == GRB.OPTIMAL:
        CDFos7.append(m.objval)
    m.setObjective(1 - quicksum(f[i] for i in range(int(N*tau))), GRB.MINIMIZE)
    m.optimize()
    if m.status == GRB.OPTIMAL:
        CDFus7.append(m.objval)
        DVHus7.append(m.objval)



