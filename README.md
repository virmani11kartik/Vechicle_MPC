## Physics Informed learning-based model predictive control for autonomous vehicle

### ABSTRACT
This project explores the hypothesis that a machine learning (ML) model can be effectively
integrated with a Model Predictive Control (MPC) controller to predict state derivatives in real
time as the vehicle states evolve. These predicted state derivatives are then processed by the MPC
controller to generate optimal control inputs, enabling the vehicle to stay on the desired trajectory
regardless of variations in external road conditions. Conventional MPC controllers rely on
predefined physics-based models and governing equations to predict future states. However,
modeling the physics for highly dynamic and irregular terrains can be exceptionally challenging
due to unforeseen variations in road conditions. The proposed ML model enhances the controller's
adaptability by capturing a broader range of system dynamics, including such irregularities, which
would otherwise be difficult to represent with traditional methods. To achieve this, a combination
of Multi-Fidelity Gaussian Process (MFGP) and Physics-Informed Neural Network (PINN)
schemes is employed to train the ML model. Training data is generated using CarSim, a highfidelity vehicle dynamics simulation tool, while MATLAB is utilized to design a generic MPC
controller that interfaces with the combined ML model, which is coded in Python. This integration
aims to demonstrate the feasibility and potential of using ML-based predictions to improve the
reliability and accuracy of MPC controllers for autonomous vehicles operating in complex and
uncertain environments.

### GENERAL FEEDBACK LOOP FOR VEHICLES
![alt text](image.png)

### TEST CASES
![alt text](image-1.png)

### MODIFIED FEEDBACK LOOP WITH ML MODEL
![alt text](image-2.png)

### MODEL ARCHITECTURE
![alt text](image-3.png)

### RESULTS
![alt text](image-4.png)

![alt text](image-5.png)
