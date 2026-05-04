# CSIT 461- Intro to AI/Knowledge Engineering
# Shahin Mehdipour Ataee
# SUNY Fredonia
# Spring 2026

# Assignment #5- MDP Value Iteration
# Aaron Burkett
# 5/1/2026

import copy
import os

Gamma = 0.9 # Discount
livingReward = 0 # Living Reward


# This matrix holds V0's of all states. Update it with better values in each iteration.
V0 = [[0,0,0,0],
      [0,0,0,0],
      [0,0,0,0]]
      
# This matrix holds the current policy. Update it with direction characters < > V ^ in each iteration.
policy = [['','','',''],
          ['','','',''],
          ['','','','']]


Vpre = copy.deepcopy(V0)
Vnext = copy.deepcopy(V0)


# This function checks whether a location is free.
def isFree(loc):
    if loc == (2,2):
        return False
    row, col = loc
    if row in range(1,3+1) and col in range(1,4+1):
        return True
    return False
    
# This function models the T probabilites: sp stands for s-prime (s')
def T(s,a,sp):
    if s == (2,4) or s == (3,4): return 1.0
    
    if (s,a,sp) == ((1,1),'n',(2,1)): return 0.8
    if (s,a,sp) == ((1,1),'n',(1,1)): return 0.1
    if (s,a,sp) == ((1,1),'n',(1,2)): return 0.1

    if (s,a,sp) == ((1,1),'s',(1,1)): return 0.9
    if (s,a,sp) == ((1,1),'s',(1,2)): return 0.1

    if (s,a,sp) == ((1,1),'e',(1,2)): return 0.8
    if (s,a,sp) == ((1,1),'e',(1,1)): return 0.1
    if (s,a,sp) == ((1,1),'e',(2,1)): return 0.1

    if (s,a,sp) == ((1,1),'w',(1,1)): return 0.9
    if (s,a,sp) == ((1,1),'w',(2,1)): return 0.1
    ############################################    
    if (s,a,sp) == ((1,2),'n',(1,2)): return 0.8
    if (s,a,sp) == ((1,2),'n',(1,1)): return 0.1
    if (s,a,sp) == ((1,2),'n',(1,3)): return 0.1

    if (s,a,sp) == ((1,2),'s',(1,2)): return 0.8
    if (s,a,sp) == ((1,2),'s',(1,1)): return 0.1
    if (s,a,sp) == ((1,2),'s',(1,3)): return 0.1

    if (s,a,sp) == ((1,2),'e',(1,3)): return 0.8
    if (s,a,sp) == ((1,2),'e',(1,2)): return 0.2

    if (s,a,sp) == ((1,2),'w',(1,1)): return 0.8
    if (s,a,sp) == ((1,2),'w',(1,2)): return 0.2
    ############################################    
    if (s,a,sp) == ((1,3),'n',(2,3)): return 0.8
    if (s,a,sp) == ((1,3),'n',(1,2)): return 0.1
    if (s,a,sp) == ((1,3),'n',(1,4)): return 0.1

    if (s,a,sp) == ((1,3),'s',(1,3)): return 0.8
    if (s,a,sp) == ((1,3),'s',(1,2)): return 0.1
    if (s,a,sp) == ((1,3),'s',(1,4)): return 0.1

    if (s,a,sp) == ((1,3),'e',(1,4)): return 0.8
    if (s,a,sp) == ((1,3),'e',(1,3)): return 0.1
    if (s,a,sp) == ((1,3),'e',(2,3)): return 0.1

    if (s,a,sp) == ((1,3),'w',(1,2)): return 0.8
    if (s,a,sp) == ((1,3),'w',(1,3)): return 0.1
    if (s,a,sp) == ((1,3),'w',(2,3)): return 0.1
    ############################################    
    if (s,a,sp) == ((1,4),'n',(2,4)): return 0.8
    if (s,a,sp) == ((1,4),'n',(1,4)): return 0.1
    if (s,a,sp) == ((1,4),'n',(1,3)): return 0.1

    if (s,a,sp) == ((1,4),'s',(1,4)): return 0.9
    if (s,a,sp) == ((1,4),'s',(1,3)): return 0.1

    if (s,a,sp) == ((1,4),'e',(1,4)): return 0.9
    if (s,a,sp) == ((1,4),'e',(2,4)): return 0.1

    if (s,a,sp) == ((1,4),'w',(1,3)): return 0.8
    if (s,a,sp) == ((1,4),'w',(1,4)): return 0.1
    if (s,a,sp) == ((1,4),'w',(2,4)): return 0.1
    ############################################    
    if (s,a,sp) == ((2,1),'n',(3,1)): return 0.8
    if (s,a,sp) == ((2,1),'n',(2,1)): return 0.2

    if (s,a,sp) == ((2,1),'s',(1,1)): return 0.8
    if (s,a,sp) == ((2,1),'s',(2,1)): return 0.2

    if (s,a,sp) == ((2,1),'e',(2,1)): return 0.8
    if (s,a,sp) == ((2,1),'e',(1,1)): return 0.1
    if (s,a,sp) == ((2,1),'e',(3,1)): return 0.1

    if (s,a,sp) == ((2,1),'w',(2,1)): return 0.8
    if (s,a,sp) == ((2,1),'w',(1,1)): return 0.1
    if (s,a,sp) == ((2,1),'w',(3,1)): return 0.1
    ############################################    
    if (s,a,sp) == ((2,3),'n',(3,3)): return 0.8
    if (s,a,sp) == ((2,3),'n',(2,3)): return 0.1
    if (s,a,sp) == ((2,3),'n',(2,4)): return 0.1

    if (s,a,sp) == ((2,3),'s',(1,3)): return 0.8
    if (s,a,sp) == ((2,3),'s',(2,3)): return 0.1
    if (s,a,sp) == ((2,3),'s',(2,4)): return 0.1

    if (s,a,sp) == ((2,3),'e',(2,4)): return 0.8
    if (s,a,sp) == ((2,3),'e',(3,3)): return 0.1
    if (s,a,sp) == ((2,3),'e',(1,3)): return 0.1

    if (s,a,sp) == ((2,3),'w',(2,3)): return 0.8
    if (s,a,sp) == ((2,3),'w',(3,3)): return 0.1
    if (s,a,sp) == ((2,3),'w',(1,3)): return 0.1
    ############################################    
    if (s,a,sp) == ((3,1),'n',(3,1)): return 0.9
    if (s,a,sp) == ((3,1),'n',(3,2)): return 0.1

    if (s,a,sp) == ((3,1),'s',(2,1)): return 0.8
    if (s,a,sp) == ((3,1),'s',(3,1)): return 0.1
    if (s,a,sp) == ((3,1),'s',(3,2)): return 0.1

    if (s,a,sp) == ((3,1),'e',(3,2)): return 0.8
    if (s,a,sp) == ((3,1),'e',(3,1)): return 0.1
    if (s,a,sp) == ((3,1),'e',(2,1)): return 0.1

    if (s,a,sp) == ((3,1),'w',(3,1)): return 0.9
    if (s,a,sp) == ((3,1),'w',(2,1)): return 0.1
    ############################################    
    if (s,a,sp) == ((3,2),'n',(3,2)): return 0.8
    if (s,a,sp) == ((3,2),'n',(3,1)): return 0.1
    if (s,a,sp) == ((3,2),'n',(3,3)): return 0.1

    if (s,a,sp) == ((3,2),'s',(3,2)): return 0.8
    if (s,a,sp) == ((3,2),'s',(3,1)): return 0.1
    if (s,a,sp) == ((3,2),'s',(3,3)): return 0.1

    if (s,a,sp) == ((3,2),'e',(3,3)): return 0.8
    if (s,a,sp) == ((3,2),'e',(3,2)): return 0.2

    if (s,a,sp) == ((3,2),'w',(3,1)): return 0.8
    if (s,a,sp) == ((3,2),'w',(3,2)): return 0.2
    ############################################    
    if (s,a,sp) == ((3,3),'n',(3,3)): return 0.8
    if (s,a,sp) == ((3,3),'n',(3,2)): return 0.1
    if (s,a,sp) == ((3,3),'n',(3,4)): return 0.1

    if (s,a,sp) == ((3,3),'s',(2,3)): return 0.8
    if (s,a,sp) == ((3,3),'s',(3,2)): return 0.1
    if (s,a,sp) == ((3,3),'s',(3,4)): return 0.1

    if (s,a,sp) == ((3,3),'e',(3,4)): return 0.8
    if (s,a,sp) == ((3,3),'e',(3,3)): return 0.1
    if (s,a,sp) == ((3,3),'e',(2,3)): return 0.1

    if (s,a,sp) == ((3,3),'w',(3,2)): return 0.8
    if (s,a,sp) == ((3,3),'w',(3,3)): return 0.1
    if (s,a,sp) == ((3,3),'w',(2,3)): return 0.1
    ############################################
    return 0

# Function to model rewards
def R(s,a,sp):
    if s == (3,4):
        return +1
    if s == (2,4):
        return -1
    return livingReward

# Function to print world
def printWorld(world):
    for row in range(len(world)-1,-1,-1):
        for num in world[row]:
            print("%5.2f" %num, end = " ")
        print()
    print('------------------------')
    for row in range(len(policy)-1,-1,-1):
        for dir in policy[row]:
            print("  %-4s" %dir, end = "")
        print()
    print('------------------------')
    

def getNextStates(s):
    # All possible s' in grid
    states = []
    for r in range(1,4):
        for c in range(1,5):
            if isFree((r,c)) or (r,c) in [(2,4),(3,4)]:
                states.append((r,c))
    return states


def valueIteration(threshold=0.001, max_iters=1000):
    global Vpre, Vnext, policy
    
    actions = ['n','s','e','w']
    
    for iteration in range(max_iters):
        delta = 0
        
        for r in range(1,4):
            for c in range(1,5):
                s = (r,c)
                
                # Skip wall
                if not isFree(s) and s not in [(2,4),(3,4)]:
                    continue
                
                # Terminal states
                if s == (2,4) or s == (3,4):
                    Vnext[r-1][c-1] = R(s,None,None)
                    policy[r-1][c-1] = 'T'
                    continue
                
                best_value = float('-inf')
                best_action = ''
                
                arrow_map = {'n':'^','s':'v','e':'>','w':'<'}
                
                # Try all actions
                for a in actions:
                    total = 0
                    
                    for sp in getNextStates(s):
                        prob = T(s,a,sp)
                        if prob > 0:
                            reward = R(s,a,sp)
                            total += prob * (reward + Gamma * Vpre[sp[0]-1][sp[1]-1])
                    
                    if total > best_value:
                        best_value = total
                        best_action = a
                
                Vnext[r-1][c-1] = best_value
                policy[r-1][c-1] = arrow_map[best_action]
                
                
                delta = max(delta, abs(best_value - Vpre[r-1][c-1]))
        
        # Copy Vnext → Vpre
        Vpre = copy.deepcopy(Vnext)
        
        # Print progress
        print(f"Iteration {iteration+1}")
        printWorld(Vpre)
        
        # Check for convergence
        if delta < threshold:
            print("Converged!")
            break


def main():
    valueIteration()

main()
