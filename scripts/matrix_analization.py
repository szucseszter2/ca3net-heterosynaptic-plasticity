from sys import path
import matplotlib.pyplot as plt
import os
import numpy as np

from helper import load_wmx


base_path = os.path.sep.join(os.path.abspath(__file__).split(os.path.sep)[:-2])

f_in = "wmx_sym_0.5_linear_het.npz"
dir_name = os.path.join(base_path, "proc_12_11_22")
alt_path= "STDP_10e-2"


counter=0
counters= []
average_values = []
max_values = []
sd_values = []
variance_values = []
interq1=[]
interq2=[]
interq3=[]
interq4=[]
interq5=[]
interq6=[]
interq7=[]


while  True:
    counter += 50

    name = "checkpoints_"+str(counter)
    if not os.path.exists(os.path.join(dir_name, alt_path, "files", name, f_in)):
        print(os.path.join(dir_name, alt_path, "files", name, f_in))
        break

    counters.append(counter)
    matrix = load_wmx(os.path.join(dir_name, alt_path, "files", name, f_in))
    

    #print(type(matrix))
    #print(matrix.shape)

    values = matrix.data

    q1, q2, q3, q4, q5, q6, q7= np.percentile(values, [25, 50, 75, 90, 95, 99, 99.5])
    interq1.append(q1)
    interq2.append(q2)
    interq3.append(q3)
    interq4.append(q4)
    interq5.append(q5)
    interq6.append(q6)
    interq7.append(q7)



   # print("Tárolt értékek száma:", len(values))
    #print("Tárolt explicit nullák száma:", np.sum(values == 0))
    #print("Tárolt nem nulla értékek száma:", np.sum(values != 0))

    #average_value = matrix.mean()
    #print("Average value:", average_value)
    real_average_value = matrix.data.mean()
    #print("Real average value:", real_average_value)
    average_values.append(real_average_value)

    max_value = matrix.data.max()
    #print("Max value:", max_value)
    max_values.append(max_value)
    sd_value = matrix.data.std()
    sd_values.append(sd_value)
    variance_value = matrix.data.var()
    variance_values.append(variance_value)
    #counter += 50

print("Counters:", counters)

print("Average values for each checkpoint:", average_values)
print("Max values for each checkpoint:", max_values)

colors = ["#005A9C", "#005B36", "#A32638", "#653A92", "#854500", "#006064", "#8B005D", "#705500", "#343478" ]
markers = ["o", "s", "^", "D", "v", "p", "<", "h", ">"]
linestyles = ["-", "--", "-.", ":", (0, (1, 10)), (0, (1, 1)), (0, (3, 10, 1, 10)), (0, (3, 10, 1, 10, 1, 10)), (5, (10, 3))]

plt.figure(figsize=(12.94, 8))
plt.title('Average Values', fontsize=26)
plt.plot(counters, average_values,  marker="*", markersize=6, color="magenta", label='Average Value')
plt.plot(counters, interq2, marker="*", markersize=6, color="gold", label="Median")

#plt.plot(counters, max_values, marker='*', color='green', label='Max Value')
#plt.plot(counters, sd_values, marker='*', color='blue', label='Standard Deviation')
#plt.plot(counters, variance_values, marker='*', color='red', label='Variance')

plt.xlabel("learning time (s)", fontsize=22)
plt.ylabel("weight value (nS)", fontsize=22)
plt.xticks(fontsize=22)
plt.yticks(fontsize=22)

plt.legend(fontsize=18)
plt.savefig(os.path.join(dir_name, alt_path,  "figures", "matrix_stat_avg.png"))

plt.figure(figsize=(12.94, 8))
#plt.plot(counters, average_values,  marker='*', color='purple', label='Average Value')
plt.plot(counters, max_values, marker="*", markersize=6, color="teal", label='Max Value')
plt.title('Max Values', fontsize=26)
#plt.plot(counters, sd_values, marker='*', color='blue', label='Standard Deviation')
#plt.plot(counters, variance_values, marker='*', color='red', label='Variance')

plt.xlabel("learning time (s)", fontsize=22)
plt.ylabel("weight value (nS)", fontsize=22)
plt.xticks(fontsize=22)
plt.yticks(fontsize=22)

plt.legend(fontsize=16)
plt.savefig(os.path.join(dir_name, alt_path, "figures", "matrix_stat_max.png"))


plt.figure(figsize=(12.94, 8))
#plt.plot(counters, average_values,  marker='*', color='purple', label='Average Value')
#plt.plot(counters, max_values, marker='*', color='green', label='Max Value')
plt.plot(counters, sd_values, marker='*', color='blue', label='Standard Deviation')
#plt.plot(counters, variance_values, marker='*', color='red', label='Variance')

plt.xlabel("learning time (s)", fontsize=22)
plt.ylabel("weight value (nS)", fontsize=22)
plt.xticks(fontsize=22)
plt.yticks(fontsize=22)

plt.legend(fontsize=16)
plt.savefig(os.path.join(dir_name, alt_path, "figures", "matrix_stat_dev.png"))

plt.figure(figsize=(12.94, 8))
#plt.plot(counters, average_values,  marker='*', color='purple', label='Average Value')
#plt.plot(counters, max_values, marker='*', color='green', label='Max Value')
#plt.plot(counters, sd_values, marker='*', color='blue', label='Standard Deviation')
plt.plot(counters, variance_values, marker='*', color='red', label='Variance')

plt.xlabel("learning time (s)", fontsize=22)
plt.ylabel("weight value (nS)", fontsize=22)
plt.xticks(fontsize=22)
plt.yticks(fontsize=22)
plt.legend(fontsize=16)
plt.savefig(os.path.join(dir_name, alt_path, "figures", "matrix_stat_var.png"))

plt.figure(figsize=(12.94, 8))

"""
plt.plot(counters, interq1,  marker=markers[0], markersize=4, color=colors[0], linestyle=linestyles[0], label='25%')
plt.plot(counters, interq2, marker=markers[1], markersize=4, color=colors[1], linestyle=linestyles[1], label='median')
plt.plot(counters, interq3, marker=markers[2], markersize=4, color=colors[2], linestyle=linestyles[2], label='75%')
plt.plot(counters, interq4, marker=markers[3], markersize=4, color=colors[3], linestyle=linestyles[3], label='90%')
plt.plot(counters, interq5, marker=markers[4], markersize=4, color=colors[4], linestyle=linestyles[4], label='95%')
plt.plot(counters, interq6, marker=markers[5], markersize=4, color=colors[5], linestyle=linestyles[5], label='99%')
plt.plot(counters, interq7, marker=markers[6], markersize=4, color=colors[6], linestyle=linestyles[6], label='99.5%')
"""
plt.plot(counters, interq1,  marker="*", markersize=4, color="purple", label='25%')
plt.plot(counters, interq2, marker="*", markersize=4, color="gold", label='median')
plt.plot(counters, interq3, marker="*", markersize=4, color="blue", label='75%')
plt.plot(counters, interq4, marker="*", markersize=4, color="red", label='90%')
plt.plot(counters, interq5, marker="*", markersize=4, color="green", label='95%')
plt.plot(counters, interq6, marker="*", markersize=4, color="brown", label='99%')
plt.plot(counters, interq7, marker="*", markersize=4, color="pink", label='99.5%')

plt.title("Percentile values", fontsize=26)

plt.xlabel("learning time (s)", fontsize= 22)
plt.ylabel("weight value (nS)", fontsize= 22)
plt.xticks(fontsize=22)
plt.yticks(fontsize=22)

plt.legend(fontsize=16)
plt.savefig(os.path.join(dir_name, alt_path, "figures", "matrix_interq.png"))

#plt.show()