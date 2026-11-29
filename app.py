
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
st.write("Compare ILP and Greedy Optimization Algorithms")

# اطلاعات وظایف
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

# تنظیم ظرفیت منابع
st.sidebar.header("Resource Capacities")

gpu_capacity = st.sidebar.slider(
    "GPU Capacity", 1, 30, 15
)

ram_capacity = st.sidebar.slider(
    "RAM Capacity", 1, 40, 20
)

energy_capacity = st.sidebar.slider(
    "Energy Capacity", 1, 30, 14
)

capacities = {
    "gpu": gpu_capacity,
    "ram": ram_capacity,
    "energy": energy_capacity
}

# الگوریتم ILP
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

    for child, parent in dependencies:
        model += x[child] <= x[parent]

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


# الگوریتم Greedy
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

        # بررسی وابستگی
        dependency_ok = all(
            parent in [j["id"] for j in selected]
            for child, parent in dependencies
            if child == job_id
        )

        if not dependency_ok:
            continue

        # بررسی ناسازگاری
        selected_ids = [j["id"] for j in selected]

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

        if all(
            sum(j[r] for j in candidate) <= capacities[r]
            for r in ["gpu", "ram", "energy"]
        ):
            selected.append(job)

    value = sum(job["value"] for job in selected)

    return selected, value


# اجرای الگوریتم‌ها
ilp_jobs, ilp_value, status = solve_ilp()
greedy_jobs, greedy_value = solve_greedy()

st.divider()

# نمایش وضعیت
st.subheader("Optimization Results")

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "ILP Total Value",
        ilp_value
    )

with col2:
    st.metric(
        "Greedy Total Value",
        greedy_value
    )

st.write("ILP Solver Status:", status)

# مقایسه وظایف
st.subheader("Selected Jobs")

result_df = pd.DataFrame({
    "Job": [j["id"] for j in jobs],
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

# نمودار مقایسه ارزش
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

# نمودار مصرف منابع
st.subheader("Resource Usage")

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
        x=["GPU", "RAM", "Energy"],
        y=usage
    ))

fig2.add_trace(go.Bar(
    name="Capacity",
    x=["GPU", "RAM", "Energy"],
    y=[capacities[r] for r in resources]
))

fig2.update_layout(
    barmode="group",
    template="plotly_white"
)

st.plotly_chart(fig2, use_container_width=True)

# نمایش وظایف انتخاب‌شده
st.subheader("Selected Task Details")

st.write("ILP:")
st.dataframe(pd.DataFrame(ilp_jobs))

st.write("Greedy:")
st.dataframe(pd.DataFrame(greedy_jobs))
