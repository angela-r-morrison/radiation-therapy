import cvxpy as cp
import numpy as np
import math
import random
import matplotlib.pyplot as plt
import pwlf
import pandas as pd
import sympy as sy
import scipy.io
import sys
from sympy import symbols, Matrix
import re

from gurobipy import *

def moment(n,psi, der_eqn_list):
  integral_eqn_list = []
  for i, eqn in enumerate(der_eqn_list):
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

def SDPup(tau: float, mu: np.ndarray, **kwargs):
	psi = kwargs.get('psi', np.array([])) # shifts
	shifted_mu = kwargs.get('shifted_mu', np.array([])) # shifted_moments
	solver = kwargs.get('solver', None) # solver choice
	verbose = kwargs.get('verbose', False) # print
	ineq = kwargs.get('ineq', False)
	
	p = len(mu)
	if len(mu) > 0:
		if mu[0] != 1:
			mu = np.insert(mu,0,1)
		p = len(mu) - 1
	else:
		raise RuntimeError('Must provide at least one raw moment')

	q = len(psi)
	if len(shifted_mu) > 0:
		if shifted_mu[0] != 0:
			shifted_mu = np.insert(shifted_mu, 0, 0)
		q = len(shifted_mu) - 1

	v = 0
	if len(psi) > 0:
		psi = np.insert(psi,0,0)
		psi = np.append(psi,1)

		if tau <= psi[1] and tau >=0:
			v = 0
		elif tau > psi[-2] and tau <= 1:
			v = q
		else:
			for i in range(1,q):
				if tau > psi[i] and tau <= psi[i+1]:
					v = i
	else:
		psi = np.insert(psi,0,0)
		psi = np.append(psi,1)
	###varaibles
	y = cp.Variable(p+q+1)

	# ###matrices
	break_points = psi.copy().tolist()
	if tau !=0:
		insert_index = next((i for i, bp in enumerate(break_points) if tau < bp), len(break_points))
		break_points.insert(insert_index, tau)
	intervals = [(break_points[i], break_points[i+1]) for i in range(len(break_points)-1)]

	X = [cp.Variable((p+1, p+1), symmetric=True) for _ in intervals]

	objective = cp.Maximize(sum(y[i]*mu[i] for i in range(p+1)) + sum(y[p+j]*shifted_mu[j] for j in range(1,q+1)))

	constraints = []

	####allow for inequalities for raw moments in primal problem
	if ineq:
		for i in range(1,p+q+1):
			constraints.append(y[i] <=0)

	###make sure positive semidefinite
	for Xi in X:
		constraints.append(Xi >> 0)

	##make sure constants for odd degree coefficents are equal to zero
	for Xi in X:
		for r in range(1, p+1):
			indices = [(a, (2*r-1)-a) for a in range(p+1) if 0 <= (2*r-1)-a <= p]
			constraints.append(sum(Xi[a,b] for (a,b) in indices) == 0)

	shift = 0

	for Xi in X:
		
		if q ==0:
			psi_sum_ell = 0
			psi_sum_q = 0
			y_sum_ell = 0
			y_sum_q = 0
		else:
			if shift <= v:
				ell = shift
			else:
				ell = shift - 1

			psi_sum_ell = sum(y[p+j]*psi[j] for j in range(1,ell+1))
			psi_sum_q = sum(y[p+j]*psi[j] for j in range(ell+1,q+1))
			y_sum_ell = sum(y[p+j] for j in range(1,ell+1)) 
			y_sum_q = sum(y[p+j] for j in range(ell+1,q+1))

		if shift <= v and tau != 0:
			# print(f'entered [{break_points[shift]},{break_points[shift+1]}] portion')
			if shift == 0:
				for r in range(p+1):
					indices = [(a, (2*r) - a) for a in range(p+1) if 0 <= (2*r) - a <= p]
					sum_X_evens = sum(Xi[a,b] for (a,b) in indices)
					y_sum_tau = 0
					if r == 0:
						y_sum_tau = math.comb(p,r) - sum(y[j]*math.pow(break_points[shift+1],j)*math.comb(p-j,r-j) for j in range(r+1)) \
									+ math.comb(p,r)*(psi_sum_ell- psi_sum_q)
					else:
						y_sum_tau = math.comb(p,r) - sum(y[j]*math.pow(break_points[shift+1],j)*math.comb(p-j,r-j) for j in range(r+1)) \
									+ math.comb(p,r)*(psi_sum_ell- psi_sum_q) + math.comb(p-1,r-1)*break_points[shift+1]*(y_sum_q - y_sum_ell)

					constraints.append(y_sum_tau == sum_X_evens)
			else:
				for r in range(p+1):
					indices = [(a, (2*r) - a) for a in range(p+1) if 0 <= (2*r) - a <= p]
					sum_X_evens = sum(Xi[a,b] for (a,b) in indices)
					y_sum_tau = 0
					if r == 0:
						y_sum_tau = math.comb(p,r) -sum(sum(y[j]*math.pow(break_points[shift],j-m)*math.pow(break_points[shift+1],m)*math.comb(j,m)*math.comb(p-j,r-m) for j in range(m,p+m-r+1)) for m in range(r+1))\
									+ math.comb(p,r)*(psi_sum_ell - psi_sum_q) + math.comb(p-1,r)*break_points[shift]*(y_sum_q - y_sum_ell)
					elif r== p:
						y_sum_tau = math.comb(p,r) -sum(sum(y[j]*math.pow(break_points[shift],j-m)*math.pow(break_points[shift+1],m)*math.comb(j,m)*math.comb(p-j,r-m) for j in range(m,p+m-r+1)) for m in range(r+1))\
									+ math.comb(p,r)*(psi_sum_ell - psi_sum_q) + math.comb(p-1,r-1)*break_points[shift+1]*(y_sum_q - y_sum_ell)
					else:
						y_sum_tau = math.comb(p,r) -sum(sum(y[j]*math.pow(break_points[shift],j-m)*math.pow(break_points[shift+1],m)*math.comb(j,m)*math.comb(p-j,r-m) for j in range(m,p+m-r+1)) for m in range(r+1))\
									+ math.comb(p,r)*(psi_sum_ell - psi_sum_q) + math.comb(p-1,r)*break_points[shift]*(y_sum_q - y_sum_ell) + math.comb(p-1,r-1)*break_points[shift+1]*(y_sum_q - y_sum_ell)

					constraints.append(y_sum_tau == sum_X_evens)
		
		else:
			# print(f'entered [{break_points[shift]},{break_points[shift+1]}] portion')
			for r in range(p+1):
				indices = [(a, (2*r) - a) for a in range(p+1) if 0 <= (2*r) - a <= p]
				sum_X_evens = sum(Xi[a,b] for (a,b) in indices)
				y_sum_1 = 0
				if r == 0:
					y_sum_1 = -sum(sum(y[j]*math.pow(break_points[shift],j-m)*math.pow(break_points[shift+1],m)*math.comb(j,m)*math.comb(p-j,r-m) for j in range(m,p+m-r+1)) for m in range(r+1))\
								+ math.comb(p,r)*(psi_sum_ell - psi_sum_q) + math.comb(p-1,r)*break_points[shift]*(y_sum_q - y_sum_ell)
				elif r== p:
					y_sum_1 = -sum(sum(y[j]*math.pow(break_points[shift],j-m)*math.pow(break_points[shift+1],m)*math.comb(j,m)*math.comb(p-j,r-m) for j in range(m,p+m-r+1)) for m in range(r+1))\
								+ math.comb(p,r)*(psi_sum_ell - psi_sum_q) + math.comb(p-1,r-1)*break_points[shift+1]*(y_sum_q - y_sum_ell)
				else:
					y_sum_1 = -sum(sum(y[j]*math.pow(break_points[shift],j-m)*math.pow(break_points[shift+1],m)*math.comb(j,m)*math.comb(p-j,r-m) for j in range(m,p+m-r+1)) for m in range(r+1))\
								+ math.comb(p,r)*(psi_sum_ell - psi_sum_q) + math.comb(p-1,r)*break_points[shift]*(y_sum_q - y_sum_ell) + math.comb(p-1,r-1)*break_points[shift+1]*(y_sum_q - y_sum_ell)

				constraints.append(y_sum_1 == sum_X_evens)

		shift += 1
	
	prob = cp.Problem(objective, constraints)
		
	if solver == 'opt':
		prob.solve(solver = cp.CVXOPT)
	elif solver == 'mos':
		prob.solve(
    solver=cp.MOSEK,
    mosek_params={
        'MSK_DPAR_INTPNT_CO_TOL_PFEAS': 1e-8,
        'MSK_DPAR_INTPNT_CO_TOL_DFEAS': 1e-8,
    			},
				)
	else:
		prob.solve(solver = cp.SCS, eps=1e-6, max_iters=10000)

	if verbose:
		print('-*-*-*-*-*-*-*-*-*-*-*-')
		print(prob.status)
		print('~~~~~~~~~~~~~~~~~~~~~~~~~~~')
		for c in prob.constraints:
			print(c)
		print('~~~~~~~~~~~~~~~~~~~~~~~~~~~')
		print('Optimal value for tau = {}: {}'.format(tau, prob.value))
		for Xi in X:
			print('Xi matrix:', Xi.value)
		print('y vector:', y.value)
		print('-*-*-*-*-*-*-*-*-*-*-*-')

	return prob.value
	
def SDPlow(tau: float, mu: np.ndarray, **kwargs):
	psi = kwargs.get('psi', np.array([])) # shifts
	shifted_mu = kwargs.get('shifted_mu', np.array([])) # shifted_moments
	solver = kwargs.get('solver', None) # solver choice
	verbose = kwargs.get('verbose', False) # print
	ineq = kwargs.get('ineq', False)
	
	p = len(mu)
	if len(mu) > 0:
		if mu[0] != 1:
			mu = np.insert(mu,0,1)
		p = len(mu) - 1
	else:
		raise RuntimeError('Must provide at least one raw moment')

	q = len(psi)
	if len(shifted_mu) > 0:
		if shifted_mu[0] != 0:
			shifted_mu = np.insert(shifted_mu, 0, 0)
		q = len(shifted_mu) - 1

	v = 0
	if len(psi) > 0:
		psi = np.insert(psi,0,0)
		psi = np.append(psi,1)

		if tau <= psi[1] and tau >=0:
			v = 0
		elif tau > psi[-2] and tau <= 1:
			v = q
		else:
			for i in range(1,q):
				if tau > psi[i] and tau <= psi[i+1]:
					v = i
	else:
		psi = np.insert(psi,0,0)
		psi = np.append(psi,1)
	###varaibles
	y = cp.Variable(p+q+1)

	# ###matrices
	break_points = psi.copy().tolist()
	if tau !=0:
		insert_index = next((i for i, bp in enumerate(break_points) if tau < bp), len(break_points))
		break_points.insert(insert_index, tau)
	intervals = [(break_points[i], break_points[i+1]) for i in range(len(break_points)-1)]

	X = [cp.Variable((p+1, p+1), symmetric=True) for _ in intervals]

	objective = cp.Minimize(sum(y[i]*mu[i] for i in range(p+1)) + sum(y[p+j]*shifted_mu[j] for j in range(1,q+1)))

	constraints = []

	####allow for inequalities for raw moments in primal problem
	if ineq:
		for i in range(1,p+q+1):
			constraints.append(y[i] <=0)

	###make sure positive semidefinite
	for Xi in X:
		constraints.append(Xi >> 0)

	##make sure constants for odd degree coefficents are equal to zero
	for Xi in X:
		for r in range(1, p+1):
			indices = [(a, (2*r-1)-a) for a in range(p+1) if 0 <= (2*r-1)-a <= p]
			constraints.append(sum(Xi[a,b] for (a,b) in indices) == 0)

	shift = 0

	for Xi in X:
		
		if q ==0:
			psi_sum_ell = 0
			psi_sum_q = 0
			y_sum_ell = 0
			y_sum_q = 0
		else:
			if shift <=v:
				ell = shift
			else:
				ell = shift - 1

			psi_sum_ell = sum(y[p+j]*psi[j] for j in range(1,ell+1))
			psi_sum_q = sum(y[p+j]*psi[j] for j in range(ell+1,q+1))
			y_sum_ell = sum(y[p+j] for j in range(1,ell+1)) 
			y_sum_q = sum(y[p+j] for j in range(ell+1,q+1))

		if shift <= v and tau != 0:
			# print(f'entered [{break_points[shift]},{break_points[shift+1]}] portion')
			if shift == 0:
				for r in range(p+1):
					indices = [(a, (2*r) - a) for a in range(p+1) if 0 <= (2*r) - a <= p]
					sum_X_evens = sum(Xi[a,b] for (a,b) in indices)
					y_sum_tau = 0
					if r == 0:
						y_sum_tau = math.comb(p,r) - sum(y[j]*math.pow(break_points[shift+1],j)*math.comb(p-j,r-j) for j in range(r+1)) \
									+ math.comb(p,r)*(psi_sum_ell- psi_sum_q)
					else:
						y_sum_tau = math.comb(p,r) - sum(y[j]*math.pow(break_points[shift+1],j)*math.comb(p-j,r-j) for j in range(r+1)) \
									+ math.comb(p,r)*(psi_sum_ell- psi_sum_q) + math.comb(p-1,r-1)*break_points[shift+1]*(y_sum_q - y_sum_ell)

					constraints.append(y_sum_tau == -sum_X_evens)
			else:
				for r in range(p+1):
					indices = [(a, (2*r) - a) for a in range(p+1) if 0 <= (2*r) - a <= p]
					sum_X_evens = sum(Xi[a,b] for (a,b) in indices)
					y_sum_tau = 0
					if r == 0:
						y_sum_tau = math.comb(p,r) -sum(sum(y[j]*math.pow(break_points[shift],j-m)*math.pow(break_points[shift+1],m)*math.comb(j,m)*math.comb(p-j,r-m) for j in range(m,p+m-r+1)) for m in range(r+1))\
									+ math.comb(p,r)*(psi_sum_ell - psi_sum_q) + math.comb(p-1,r)*break_points[shift]*(y_sum_q - y_sum_ell)
					elif r== p:
						y_sum_tau = math.comb(p,r) -sum(sum(y[j]*math.pow(break_points[shift],j-m)*math.pow(break_points[shift+1],m)*math.comb(j,m)*math.comb(p-j,r-m) for j in range(m,p+m-r+1)) for m in range(r+1))\
									+ math.comb(p,r)*(psi_sum_ell - psi_sum_q) + math.comb(p-1,r-1)*break_points[shift+1]*(y_sum_q - y_sum_ell)
					else:
						y_sum_tau = math.comb(p,r) -sum(sum(y[j]*math.pow(break_points[shift],j-m)*math.pow(break_points[shift+1],m)*math.comb(j,m)*math.comb(p-j,r-m) for j in range(m,p+m-r+1)) for m in range(r+1))\
									+ math.comb(p,r)*(psi_sum_ell - psi_sum_q) + math.comb(p-1,r)*break_points[shift]*(y_sum_q - y_sum_ell) + math.comb(p-1,r-1)*break_points[shift+1]*(y_sum_q - y_sum_ell)

					constraints.append(y_sum_tau == -sum_X_evens)
		
		else:
			# print(f'entered [{break_points[shift]},{break_points[shift+1]}] portion')
			for r in range(p+1):
				indices = [(a, (2*r) - a) for a in range(p+1) if 0 <= (2*r) - a <= p]
				sum_X_evens = sum(Xi[a,b] for (a,b) in indices)
				y_sum_1 = 0
				if r == 0:
					y_sum_1 = -sum(sum(y[j]*math.pow(break_points[shift],j-m)*math.pow(break_points[shift+1],m)*math.comb(j,m)*math.comb(p-j,r-m) for j in range(m,p+m-r+1)) for m in range(r+1))\
								+ math.comb(p,r)*(psi_sum_ell - psi_sum_q) + math.comb(p-1,r)*break_points[shift]*(y_sum_q - y_sum_ell)
				elif r== p:
					y_sum_1 = -sum(sum(y[j]*math.pow(break_points[shift],j-m)*math.pow(break_points[shift+1],m)*math.comb(j,m)*math.comb(p-j,r-m) for j in range(m,p+m-r+1)) for m in range(r+1))\
								+ math.comb(p,r)*(psi_sum_ell - psi_sum_q) + math.comb(p-1,r-1)*break_points[shift+1]*(y_sum_q - y_sum_ell)
				else:
					y_sum_1 = -sum(sum(y[j]*math.pow(break_points[shift],j-m)*math.pow(break_points[shift+1],m)*math.comb(j,m)*math.comb(p-j,r-m) for j in range(m,p+m-r+1)) for m in range(r+1))\
								+ math.comb(p,r)*(psi_sum_ell - psi_sum_q) + math.comb(p-1,r)*break_points[shift]*(y_sum_q - y_sum_ell) + math.comb(p-1,r-1)*break_points[shift+1]*(y_sum_q - y_sum_ell)

				constraints.append(y_sum_1 == -sum_X_evens)

		shift += 1
	
	prob = cp.Problem(objective, constraints)
		
	if solver == 'opt':
		prob.solve(solver = cp.CVXOPT)
	elif solver == 'mos':
		prob.solve(
    solver=cp.MOSEK,
    mosek_params={
        'MSK_DPAR_INTPNT_CO_TOL_PFEAS': 1e-8,
        'MSK_DPAR_INTPNT_CO_TOL_DFEAS': 1e-8,
    			},
				)
	else:
		prob.solve(solver = cp.SCS, eps=1e-6, max_iters=10000)

	if verbose:
		print('-*-*-*-*-*-*-*-*-*-*-*-')
		print(prob.status)
		print('~~~~~~~~~~~~~~~~~~~~~~~~~~~')
		for c in prob.constraints:
			print(c)
		print('~~~~~~~~~~~~~~~~~~~~~~~~~~~')
		print('Optimal value for tau = {}: {}'.format(tau, prob.value))
		for Xi in X:
			print('Xi matrix:', Xi.value)
		print('y vector:', y.value)
		print('-*-*-*-*-*-*-*-*-*-*-*-')

	return prob.value

xg = [0, 0.1, 0.2, 0.5, 0.7, 1]
yg = [0, 0.5*0.1, 1.5*0.2-0.1 ,1.66666666*0.5-0.13333333 , 0.7 + 0.2, 1 ]
my_pwlf = pwlf.PiecewiseLinFit(xg, yg)

my_pwlf.fit_with_breaks(xg)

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

der_eqn_list = [sy.diff(eqn, x).simplify() for eqn in eqn_list]
der_f_list = [sy.lambdify(x, der_eqn) for der_eqn in der_eqn_list]

n = 200
mu = np.zeros(2)
mu[0] = moment(1,0,der_eqn_list)
mu[1] = moment(2,0,der_eqn_list)


psi = np.array([0.35, 0.5])
# psi = np.array([0.35])
shifted_mu = np.zeros(2)
shifted_mu[0] = moment(1,psi[0],der_eqn_list)
shifted_mu[1] = moment(1,psi[1],der_eqn_list)

taus = []
xt = np.linspace(0,1,n)
yt2 = 1 - my_pwlf.predict(xt)

obj_vals_up = []
obj_vals_low = []
shifted_obj_vals_up = []
shifted_obj_vals_low = []

for taui in range(n+1):
	tau = float(taui/n)
	taus.append(tau)
	obj_vals_up.append(1-SDPup(tau, mu))
	obj_vals_low.append(1-SDPlow(tau, mu))
	shifted_obj_vals_up.append(1-SDPup(tau, mu, psi = psi, shifted_mu = shifted_mu))
	shifted_obj_vals_low.append(1-SDPlow(tau, mu, psi = psi, shifted_mu = shifted_mu))


eqn_list = []
f_list = []
for i in range(my_pwlf.n_segments):
    eqn_list.append(get_symbolic_eqn(my_pwlf, i + 1))
    f_list.append(sy.lambdify(x, eqn_list[-1]))

"""
calculates the derivatives of the symbolic equations stored in eqn_list and
then converts those derivatives into lambdified functions for numerical evaluation.
"""
derivative_eqn_list = [sy.diff(eqn, x).simplify() for eqn in eqn_list]
derivative_f_list = [sy.lambdify(x, derivative_eqn) for derivative_eqn in derivative_eqn_list]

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


