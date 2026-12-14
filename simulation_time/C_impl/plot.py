import argparse
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Parse command-line arguments
parser = argparse.ArgumentParser()
parser.add_argument('--mse_path', type=str, required=True,
                    help='Path to the test MSE CSV file')
parser.add_argument('--time_path', type=str, required=True,
                    help='Path to the execution time CSV file')
args = parser.parse_args()

# Read the first CSV file
df1 = pd.read_csv(args.mse_path, header=None)
df1.columns = ['Block Size', 'Test MSE']

# Read the second CSV file
df2 = pd.read_csv(args.time_path, header=None)
df2.columns = ['Block Size', 'Forward Propagation',
               'Backward Propagation', 'Total']

# Extract the x values
x = df1['Block Size']
x = np.log2(x)

# Extract the y values for the first plot
y1 = df1['Test MSE']

# Extract the y values for the second plot
forward = df2['Forward Propagation']
backward = df2['Backward Propagation']
total = df2['Total']

# Create a figure and axes
fig, ax1 = plt.subplots(figsize=(6, 4))

# Plot the first line
ax1.errorbar(
    x, forward,
    yerr=fwd_time_std,
    fmt='-s',
    label='Forward Propagation',
    color='burlywood',
    capsize=4,
    markersize=3,
    elinewidth=1.2,
    linewidth=1.5
)

ax1.errorbar(
    x, backward,
    yerr=bwd_time_std,
    fmt='-s',
    label='Backward Propagation',
    color='darkgoldenrod',
    capsize=4,
    markersize=3,
    elinewidth=1.2,
    linewidth=1.5
)

ax1.errorbar(
    x, total,
    yerr=total_time_std,
    fmt='-s',
    label='Total Time',
    color='orange',
    capsize=4,
    markersize=3,
    elinewidth=1.2,
    linewidth=1.5
)

# ax1.set_ylabel('Time (milliseconds)')
ax1.tick_params(axis='y')

# Create a second y-axis
ax2 = ax1.twinx()

# Plot the other lines with error bars
ax2.errorbar(
    x, y1,
    yerr=mse_std,
    fmt='-o',
    label='Test MSE',
    color='dodgerblue',
    capsize=4,
    markersize=3,
    elinewidth=1.2,
    linewidth=1.5
)
ax2.tick_params(axis='y')

# Set x-axis ticks
ax1.set_xticks(x)
ax1.set_xticklabels(df1['Block Size'])

# Add a legend
lines, labels = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
legend = ax1.legend(lines + lines2, labels + labels2, loc='upper center', bbox_to_anchor=(0.5, 1.2), ncol=2)

for text in legend.get_texts():
    text.set_fontsize('medium')  # Set the font size of legend text

fig.tight_layout()
plt.show()