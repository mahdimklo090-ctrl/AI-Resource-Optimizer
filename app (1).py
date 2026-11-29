
import streamlit as st
import pulp
import pandas as pd
import plotly.graph_objects as go

st.set_page_config(
    page_title="AI Resource Optimizer",
    page_icon="☁️",
    layout="wide"
)

st.title("☁️ AI Resource Allocation Dashboard")
st.write("Optimize AI jobs using ILP and Greedy algorithms")

# -----------------------------
# 1. Project data
# -----------------------------

jobs = [
    {"id": "A", "name": "Data Preprocessing",
     "value": 30, "gpu": 3, "ram": 4, "energy": 2},

    {"id": "B", "name": "Model Training",
     "value": 60, "gpu": 6, "ram": 8, "energy": 5},

    {"id": "C", "name": "Fine Tuning",
     "value": 50, "gpu": 5, "ram": 6, "energy": 4},

    {"id": "D", "name": "Data Pipeline",
     "value": 40, "gpu": 4, "ram": 5, "energy": 3},

    {"id": "E", "name": "Alternative Training",
     "value": 55, "gpu": 6, "ram": 7, "energy": 5},

    {"id": "F", "name": "Feature Service",
     "value": 25, "gpu": 2, "ram": 3, "energy": 2}
]

dependencies = [("C", "A")]
conflicts = [("B", "E")]

# -----------------------------
# 2. Resource capacities
# -----------------------------

st.sidebar.header("Resource Capacities")

gpu_capacity = st.sidebar.slider("GPU Capacity", 1, 30, 15)
ram_capacity = st.sidebar.slider("RAM Capacity", 1, 40, 20)
energy_capacity = st.sidebar.slider("Energy Capacity", 1, 30, 14)

capacities = {
    "gpu": gpu_capacity,
    "ram": ram_capacity,
    "energy": energy_capacity
}

# -----------------------------
# 3. ILP optimization
# -----------------------------

def solve_ilp():

    model = pulp.LpProblem(
        "AI_Resource_Allocation",
        pulp.LpMaximize
    )

    x = {
        job["id"]: model.add_variable(
            f"x_{job['id']}",
            cat="Binary"
        )
        for job in jobs
    }

    model += pulp.lpSum(
        job["value"] * x[job["id"]]
        for job in jobs
    )

    for resource in ["gpu", "ram", "energy"]:
        model += pulp.lpSum(
            job[resource] * x[job["id"]]
            for job in jobs
        ) <= capacities[resource]

    # Dependencies
    for child, parent in dependencies:
        model += x[child] <= x[parent]

    # Mutual exclusivity
    for a, b in conflicts:
        model += x[a] + x[b] <= 1

    stats = model.solve(pulp.COIN_CMD(msg=False))

    if stats.status_str != "Optimal":
        return [], 0, stats.status_str

    selected = [
        job for job in jobs
        if x[job["id"]].value() > 0.5
    ]

    value = sum(job["value"] for job in selected)

    return selected, value, stats.status_str


# -----------------------------
# 4. Greedy optimization
# -----------------------------

def solve_greedy():

    def score(job):
        cost = sum(
            job[r] / capacities[r]
            for r in ["gpu", "ram", "energy"]
        )
        return job["value"] / cost

    ordered = sorted(
        jobs,
        key=score,
        reverse=True
    )

    selected = []

    for job in ordered:

        job_id = job["id"]
        selected_ids = [j["id"] for j in selected]

        # Check dependencies
        dependency_ok = all(
            parent in selected_ids
            for child, parent in dependencies
            if child == job_id
        )

        if not dependency_ok:
            continue

        # Check conflicts
        conflict_ok = all(
            not (
                (job_id == a and b in selected_ids)
                or
                (job_id == b and a in selected_ids)
            )
            for a, b in conflicts
        )

        if not conflict_ok:
            continue

        candidate = selected + [job]

        # Check resource capacities
        if all(
            sum(j[r] for j in candidate) <= capacities[r]
            for r in ["gpu", "ram", "energy"]
        ):
            selected.append(job)

    value = sum(job["value"] for job in selected)

    return selected, value


# -----------------------------
# 5. Helper functions
# -----------------------------

def resource_usage(selected):
    return {
        r: sum(job[r] for job in selected)
        for r in ["gpu", "ram", "energy"]
    }


def find_bottleneck(selected):
    usage = resource_usage(selected)

    utilization = {
        r: usage[r] / capacities[r] * 100
        for r in capacities
    }

    bottleneck = max(utilization, key=utilization.get)

    return bottleneck, utilization, usage


def create_roadmap(selected):

    selected_ids = {job["id"] for job in selected}
    remaining = selected.copy()
    roadmap = []
    completed = set()

    while remaining:

        ready_job = None

        for job in remaining:
            parents = [
                parent
                for child, parent in dependencies
                if child == job["id"] and parent in selected_ids
            ]

            if all(parent in completed for parent in parents):
                ready_job = job
                break

        if ready_job is None:
            break

        roadmap.append(ready_job)
        completed.add(ready_job["id"])
        remaining.remove(ready_job)

    return roadmap


# -----------------------------
# 6. Run algorithms
# -----------------------------

ilp_jobs, ilp_value, status = solve_ilp()
greedy_jobs, greedy_value = solve_greedy()

st.divider()

# -----------------------------
# 7. Optimization results
# -----------------------------

st.header("Optimization Results")

col1, col2, col3 = st.columns(3)

col1.metric("ILP Total Value", ilp_value)
col2.metric("Greedy Total Value", greedy_value)
col3.metric("ILP Solver Status", status)

st.subheader("Selected Jobs Comparison")

result_df = pd.DataFrame({
    "Job": [j["id"] for j in jobs],
    "Task": [j["name"] for j in jobs],
    "ILP": [
        "Selected" if j in ilp_jobs else "Not Selected"
        for j in jobs
    ],
    "Greedy": [
        "Selected" if j in greedy_jobs else "Not Selected"
        for j in jobs
    ]
})

st.dataframe(result_df, use_container_width=True)

# -----------------------------
# 8. Value comparison chart
# -----------------------------

st.subheader("Value Comparison")

fig = go.Figure()

fig.add_trace(go.Bar(
    x=["ILP", "Greedy"],
    y=[ilp_value, greedy_value],
    text=[ilp_value, greedy_value],
    textposition="outside"
))

fig.update_layout(
    yaxis_title="Total Value",
    template="plotly_white"
)

st.plotly_chart(fig, use_container_width=True)

# -----------------------------
# 9. Resource usage chart
# -----------------------------

st.subheader("Resource Usage")

resource_names = ["GPU", "RAM", "Energy"]
resources = ["gpu", "ram", "energy"]

fig2 = go.Figure()

for name, selected in [
    ("ILP", ilp_jobs),
    ("Greedy", greedy_jobs)
]:
    usage = [
        sum(j[r] for j in selected)
        for r in resources
    ]

    fig2.add_trace(go.Bar(
        name=name,
        x=resource_names,
        y=usage
    ))

fig2.add_trace(go.Bar(
    name="Capacity",
    x=resource_names,
    y=[capacities[r] for r in resources]
))

fig2.update_layout(
    barmode="group",
    yaxis_title="Resource Units",
    template="plotly_white"
)

st.plotly_chart(fig2, use_container_width=True)

# -----------------------------
# 10. Bottleneck detection
# -----------------------------

st.divider()
st.header("Resource Bottleneck Analysis")

for algorithm_name, selected in [
    ("ILP", ilp_jobs),
    ("Greedy", greedy_jobs)
]:

    bottleneck, utilization, usage = find_bottleneck(selected)

    st.subheader(f"{algorithm_name} Bottleneck")

    st.write(
        f"Most utilized resource: **{bottleneck.upper()}**"
    )

    bottleneck_df = pd.DataFrame({
        "Resource": ["GPU", "RAM", "Energy"],
        "Used": [usage[r] for r in resources],
        "Capacity": [capacities[r] for r in resources],
        "Utilization (%)": [
            round(utilization[r], 1) for r in resources
        ]
    })

    st.dataframe(bottleneck_df, use_container_width=True)

    st.progress(
        min(100, int(utilization[bottleneck])),
        text=f"{bottleneck.upper()} utilization: "
             f"{utilization[bottleneck]:.1f}%"
    )

# -----------------------------
# 11. Execution roadmap
# -----------------------------

st.divider()
st.header("Optimal Execution Roadmap")

roadmap = create_roadmap(ilp_jobs)

if roadmap:

    st.write(
        "The following execution order respects the selected task dependencies:"
    )

    for index, job in enumerate(roadmap, start=1):
        st.write(
            f"**Step {index}: {job['id']} - {job['name']}** "
            f"(Value: {job['value']})"
        )

        for child, parent in dependencies:
            if child == job["id"]:
                st.caption(
                    f"Dependency: Task {parent} must be completed first."
                )

else:
    st.warning("No valid execution roadmap could be generated.")

# -----------------------------
# 12. Algorithm analysis
# -----------------------------

st.divider()
st.header("Algorithmic Analysis")

difference = ilp_value - greedy_value

st.write(f"ILP achieved a total value of **{ilp_value}**.")
st.write(f"Greedy achieved a total value of **{greedy_value}**.")
st.write(f"The value difference is **{difference}**.")

if difference > 0:

    st.info(
        "ILP found a better combination of tasks because it optimizes "
        "the total value while considering all resource constraints, "
        "dependencies, and conflicts."
    )

elif difference == 0:

    st.success(
        "Both algorithms found solutions with the same total value "
        "for the current resource capacities."
    )

else:

    st.warning(
        "The current Greedy result is higher than the reported ILP result. "
        "Check the solver status and model configuration."
    )

greedy_ids = {j["id"] for j in greedy_jobs}
ilp_ids = {j["id"] for j in ilp_jobs}

greedy_only = greedy_ids - ilp_ids
ilp_only = ilp_ids - greedy_ids

st.write(
    "**Tasks selected only by Greedy:**",
    ", ".join(sorted(greedy_only)) if greedy_only else "None"
)

st.write(
    "**Tasks selected only by ILP:**",
    ", ".join(sorted(ilp_only)) if ilp_only else "None"
)

if (
    capacities == {"gpu": 15, "ram": 20, "energy": 14}
    and greedy_ids == {"A", "C", "D", "F"}
    and ilp_ids == {"A", "B", "D", "F"}
):

    st.warning(
        "In this scenario, Greedy selects task C (Fine Tuning) before "
        "task B (Model Training). This uses resources that would be needed "
        "for B. As a result, Greedy cannot add B afterward. "
        "ILP selects B instead of C and achieves a higher total value."
    )

# -----------------------------
# 13. Selected task details
# -----------------------------

st.divider()
st.header("Selected Task Details")

st.subheader("ILP")
st.dataframe(pd.DataFrame(ilp_jobs), use_container_width=True)

st.subheader("Greedy")
st.dataframe(pd.DataFrame(greedy_jobs), use_container_width=True)

st.caption(
    "AI Resource Optimizer | ILP vs Greedy | Algorithm Design Project"
)
