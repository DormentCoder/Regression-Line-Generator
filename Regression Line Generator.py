import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from IPython.display import HTML, display

x = np.array([1.0, 2.0, 3.0])
y = np.array([2.0, 3.0, 5.0])
learning_rate = 0.1
n_iterations = 300
intercept = 0.0
slope = 0.0
prediction = intercept + slope * x
J = 0.5 * np.mean((prediction - y)**2)
parameter_history = [[intercept, slope]]
loss_history = [0.5 * np.mean((intercept + slope * x - y)**2)]
intercept = 0.0
slope = 0.0
parameter_history = [[intercept, slope]]
loss_history = [
    0.5 * np.mean((intercept + slope * x - y)**2)
]

for step in range(n_iterations):
    predictions = intercept + slope * x
    errors = predictions - y
    gradient_intercept = np.mean(errors)
    gradient_slope = np.mean(errors * x)
    new_intercept = intercept - learning_rate * gradient_intercept
    new_slope = slope - learning_rate * gradient_slope
    new_predictions = new_intercept + new_slope * x
    new_loss = 0.5 * np.mean((new_predictions - y)**2)
    if not np.isfinite(new_loss) or new_loss > 1e10:
        print(F"Stopped before step {step+1}. Reduce the learning rate.")
        break
    intercept, slope = new_intercept, new_slope
    parameter_history.append([intercept, slope])
    loss_history.append(new_loss)

parameter_history = np.array(parameter_history)
loss_history = np.array(loss_history)
X = np.column_stack([np.ones_like(x),x])
ols_intercept, ols_slope = np.linalg.lstsq(X, y, rcond=None)[0]
ols_loss = 0.5 * np.mean((ols_intercept + ols_slope * x -y)**2)
print(f"Final intercept: {intercept:.4f}")
print(f"Final slope: {slope:.4f}")
print(f"Final loss: {loss_history[-1]:.6f}")
fig, (ax_fit, ax_loss) = plt.subplots(1, 2, figsize=(12,5))
fig.subplots_adjust(top=0.78, bottom=0.15, wspace=0.28)
fig.suptitle("Gradient descent for simple linear regression", fontsize=16)
status = fig.text(0.5, 0.86, "", ha="center", fontsize=11)
x_line = np.linspace(0.5, 3.5, 100)
ax_fit.scatter(x, y, color="steelblue", s=80, label = "Observed data", zorder=3)
ax_fit.plot(
    x_line,
    ols_intercept+ols_slope * x_line,
    "--",
    color="grey",
    label="Least-squares solution"
)

regression_line, = ax_fit.plot(
    [], [],
    color="darkorange", 
    linewidth = 2.5,
    label="Gradient descent"
)

ax_fit.set(
    xlim=(0.5, 3.5),
    ylim=(-1,7),
    xlabel="Input x",
    ylabel="Outcome y",
    title="Regression line"
)
ax_fit.legend(fontsize=9)
ax_fit.grid(alpha=0.25)

warning=ax_fit.text(
    0.5, 0.03,"", transform=ax_fit.transAxes,
    ha="center", color="crimson", fontsize = 9
)

loss_line, = ax_loss.plot([],[], color="seagreen", linewidth=2)
loss_point, = ax_loss.plot([],[],"o",color="darkorange")

ax_loss.axhline(
    ols_loss, linestyle="--", color="grey",
    label="Least-squares minimum"
)

ax_loss.set(
    xlim=(0, max(len(loss_history)-1,1)),
    ylim=(
        min(loss_history.min(), ols_loss)*0.7,
        loss_history.max() *1.5
    ),
    xlabel = "Completed updates",
    ylabel = "Loss J (half-MSE)",
    title = "Loss during learning"
)

ax_loss.set_yscale("log")
ax_loss.legend(fontsize=9)
ax_loss.grid(alpha=0.25)

def update(step):
    current_intercept, current_slope = parameter_history[step]
    fitted_y = current_intercept + current_slope * x_line
    regression_line.set_data(x_line, fitted_y)
    loss_line.set_data(
        np.arange(step+1),
        loss_history[:step+1]
    )
    loss_point.set_data([step],[loss_history[step]])
    status.set_text(
        f"Step {step}    "
        f"Intercept = {current_intercept:.4f}   "
        f"Slope = {current_slope:.4f}   "
        f"Loss = {loss_history[step]:.6g}   "
    )
    outside_axes = fitted_y.min() < -1 or fitted_y.max() > 7
    warning.set_text(
        "Line extends outside the axes" if outside_axes else ""
    )
    return regression_line, loss_line, loss_point, status, warning
last_step = len(loss_history) -1
frames = np.unique(np.concatenate([
    np.arange(min(21, last_step+1)),
    np.linspace(0, last_step, min(100, last_step+1), dtype=int)
]))

animation = FuncAnimation(
    fig,
    update,
    frames=frames,
    interval=120,
    repeat=False
)

plt.close(fig)
display(HTML(animation.to_jshtml()))