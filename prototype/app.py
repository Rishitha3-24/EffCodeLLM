import streamlit as st
import time
import json
import subprocess
import tempfile
import os
from pathlib import Path

from backend import EffCodeLLM


# ============================================================
# CONFIG
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TEST_DATASET = (
    PROJECT_ROOT
    / "data_pipeline"
    / "processed"
    / "test.json"
)

TIMEOUT = 5

COMPILATION_WEIGHT = 0.5
CORRECTNESS_WEIGHT = 2.0
EFFICIENCY_WEIGHT = 0.5


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="EffCodeLLM",
    page_icon="⚡",
    layout="wide"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 48px;
        font-weight: 700;
        text-align: center;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        font-size: 20px;
        margin-bottom: 35px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():

    return EffCodeLLM()


# ============================================================
# LOAD APPS TEST DATA
# ============================================================

@st.cache_data
def load_test_data():

    with open(
        TEST_DATASET,
        "r",
        encoding="utf-8"
    ) as f:

        return json.load(f)


# ============================================================
# CODE EXTRACTION
# ============================================================

def extract_code(text):

    text = text.strip()

    if "```python" in text:

        text = text.split(
            "```python",
            1
        )[1]

        if "```" in text:

            text = text.split(
                "```",
                1
            )[0]

    elif "```" in text:

        text = text.split(
            "```",
            1
        )[1]

        if "```" in text:

            text = text.split(
                "```",
                1
            )[0]

    return text.strip()


# ============================================================
# RUN GENERATED CODE
# ============================================================

def run_code(
    code,
    test_input
):

    start_time = time.perf_counter()

    file_path = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".py",
            delete=False,
            encoding="utf-8"
        ) as f:

            f.write(code)

            file_path = f.name

        result = subprocess.run(
            [
                "python",
                file_path
            ],

            input=str(test_input),

            text=True,

            capture_output=True,

            timeout=TIMEOUT
        )

        elapsed = (
            time.perf_counter()
            - start_time
        )

        return {
            "compiled":
                result.returncode == 0,

            "output":
                result.stdout.strip(),

            "error":
                result.stderr.strip(),

            "time":
                elapsed
        }

    except subprocess.TimeoutExpired:

        elapsed = (
            time.perf_counter()
            - start_time
        )

        return {
            "compiled": True,
            "output": "",
            "error": "Execution timeout",
            "time": elapsed
        }

    except Exception as e:

        elapsed = (
            time.perf_counter()
            - start_time
        )

        return {
            "compiled": False,
            "output": "",
            "error": str(e),
            "time": elapsed
        }

    finally:

        if file_path:

            try:

                if os.path.exists(
                    file_path
                ):

                    os.remove(
                        file_path
                    )

            except Exception:
                pass


# ============================================================
# EVALUATE ONE CANDIDATE
# ============================================================

def evaluate_code(
    code,
    problem
):

    input_output = problem.get(
        "input_output"
    )

    # --------------------------------------------------------
    # Parse input_output if stored as JSON string
    # --------------------------------------------------------

    if isinstance(
        input_output,
        str
    ):

        try:

            input_output = json.loads(
                input_output
            )

        except Exception:

            return {
                "compilation": 0.0,
                "correctness": 0.0,
                "efficiency": 0.0,
                "fused_reward": 0.0,
                "passed": 0,
                "total": 0,
                "error":
                    "Could not parse test cases."
            }

    # --------------------------------------------------------
    # Validate
    # --------------------------------------------------------

    if not isinstance(
        input_output,
        dict
    ):

        return {
            "compilation": 0.0,
            "correctness": 0.0,
            "efficiency": 0.0,
            "fused_reward": 0.0,
            "passed": 0,
            "total": 0,
            "error":
                "Invalid input/output format."
        }

    inputs = input_output.get(
        "inputs",
        []
    )

    outputs = input_output.get(
        "outputs",
        []
    )

    total = min(
        len(inputs),
        len(outputs)
    )

    if total == 0:

        return {
            "compilation": 0.0,
            "correctness": 0.0,
            "efficiency": 0.0,
            "fused_reward": 0.0,
            "passed": 0,
            "total": 0,
            "error":
                "No test cases found."
        }

    # --------------------------------------------------------
    # Run test cases
    # --------------------------------------------------------

    passed = 0

    execution_times = []

    compilation_success = False

    first_error = ""

    for i in range(total):

        result = run_code(
            code,
            inputs[i]
        )

        if result["compiled"]:

            compilation_success = True

        if (
            result["error"]
            and not first_error
        ):

            first_error = result[
                "error"
            ]

        if result["compiled"]:

            actual = (
                result["output"]
            )

            expected = str(
                outputs[i]
            ).strip()

            actual_normalized = (
                " ".join(
                    actual.split()
                )
            )

            expected_normalized = (
                " ".join(
                    expected.split()
                )
            )

            if (
                actual_normalized
                == expected_normalized
            ):

                passed += 1

                execution_times.append(
                    result["time"]
                )

    # --------------------------------------------------------
    # Compilation
    # --------------------------------------------------------

    compilation_score = (
        1.0
        if compilation_success
        else 0.0
    )

    # --------------------------------------------------------
    # Correctness
    # --------------------------------------------------------

    correctness_score = (
        passed / total
    )

    # --------------------------------------------------------
    # Efficiency
    # --------------------------------------------------------

    if (
        correctness_score >= 0.999
        and execution_times
    ):

        avg_time = (
            sum(execution_times)
            / len(execution_times)
        )

        efficiency_score = (
            1.0
            / (
                1.0
                + 10.0 * avg_time
            )
        )

    else:

        efficiency_score = 0.0

    # --------------------------------------------------------
    # Fused reward
    # --------------------------------------------------------

    fused_reward = (
        COMPILATION_WEIGHT
        * compilation_score
        +
        CORRECTNESS_WEIGHT
        * correctness_score
        +
        EFFICIENCY_WEIGHT
        * efficiency_score
    )

    return {
        "compilation":
            compilation_score,

        "correctness":
            correctness_score,

        "efficiency":
            efficiency_score,

        "fused_reward":
            fused_reward,

        "passed":
            passed,

        "total":
            total,

        "error":
            first_error
    }


# ============================================================
# HEADER
# ============================================================

st.markdown(
    """
    <div class="main-title">
        ⚡ EffCodeLLM
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="subtitle">
        Efficient & Correct Code Generation
        using DC-GRPO
    </div>
    """,
    unsafe_allow_html=True
)

st.divider()


# ============================================================
# LOAD MODEL + DATA
# ============================================================

with st.spinner(
    "Loading EffCodeLLM..."
):

    generator = load_model()

    test_data = load_test_data()


# ============================================================
# INPUT MODE
# ============================================================

st.header("📝 Coding Problem")

mode = st.radio(
    "Choose input mode",

    [
        "Custom Problem",
        "APPS Test Problem"
    ],

    horizontal=True
)


# ============================================================
# CUSTOM PROBLEM
# ============================================================

if mode == "Custom Problem":

    problem = st.text_area(
        "Enter your programming problem:",

        height=180,

        placeholder=(
            "Example: Given an integer N, "
            "print all prime numbers from 2 to N."
        )
    )

    selected_problem = None


# ============================================================
# APPS PROBLEM
# ============================================================

else:

    problem_numbers = list(
        range(
            len(test_data)
        )
    )

    selected_index = st.selectbox(
        "Select an APPS test problem:",

        problem_numbers,

        format_func=lambda x:
            f"Problem {x + 1}"
    )

    selected_problem = (
        test_data[selected_index]
    )

    problem = selected_problem.get(
        "question",
        selected_problem.get(
            "problem",
            ""
        )
    )

    st.text_area(
        "Selected problem:",

        problem,

        height=180,

        disabled=True
    )


# ============================================================
# GENERATE 5 CANDIDATES
# ============================================================

if st.button(
    "🚀 Generate 5 Solutions",

    use_container_width=True,

    type="primary"
):

    if not problem.strip():

        st.warning(
            "Please enter a coding problem."
        )

    else:

        with st.spinner(
            "Generating 5 candidate solutions..."
        ):

            start = time.perf_counter()

            candidates = (
                generator.generate_candidates(
                    problem,
                    num_candidates=5
                )
            )

            generation_time = (
                time.perf_counter()
                - start
            )

        st.session_state[
            "candidates"
        ] = candidates

        st.session_state[
            "generation_time"
        ] = generation_time

        st.session_state[
            "selected_problem"
        ] = selected_problem

        # Clear previous evaluation
        st.session_state.pop(
            "evaluation_results",
            None
        )


# ============================================================
# DISPLAY CANDIDATES
# ============================================================

if "candidates" in st.session_state:

    st.divider()

    st.header(
        "💻 Generated Candidates"
    )

    candidates = (
        st.session_state[
            "candidates"
        ]
    )

    st.caption(
        f"Generated {len(candidates)} "
        f"candidate solutions in "
        f"{st.session_state['generation_time']:.2f} "
        f"seconds."
    )

    for candidate in candidates:

        candidate_number = (
            candidate["candidate"]
        )

        code = extract_code(
            candidate["code"]
        )

        with st.expander(
            f"Candidate {candidate_number}",
            expanded=(
                candidate_number == 1
            )
        ):

            st.code(
                code,
                language="python"
            )


# ============================================================
# EVALUATE ALL CANDIDATES
# ============================================================

if (
    "candidates" in st.session_state
    and st.session_state.get(
        "selected_problem"
    ) is not None
):

    st.divider()

    if st.button(
        "🧪 Evaluate All 5 Candidates",

        use_container_width=True
    ):

        all_results = []

        with st.spinner(
            "Running test cases and calculating rewards..."
        ):

            for candidate in (
                st.session_state[
                    "candidates"
                ]
            ):

                code = extract_code(
                    candidate["code"]
                )

                result = evaluate_code(
                    code,

                    st.session_state[
                        "selected_problem"
                    ]
                )

                result[
                    "candidate"
                ] = candidate[
                    "candidate"
                ]

                result[
                    "code"
                ] = code

                all_results.append(
                    result
                )

        st.session_state[
            "evaluation_results"
        ] = all_results


# ============================================================
# DISPLAY EVALUATION
# ============================================================

if "evaluation_results" in st.session_state:

    st.divider()

    st.header(
        "📊 Candidate Evaluation"
    )

    results = (
        st.session_state[
            "evaluation_results"
        ]
    )

    for result in results:

        candidate_number = (
            result["candidate"]
        )

        st.subheader(
            f"Candidate {candidate_number}"
        )

        col1, col2, col3, col4 = (
            st.columns(4)
        )

        # ----------------------------------------------------
        # Compilation
        # ----------------------------------------------------

        with col1:

            if (
                result["compilation"]
                == 1
            ):

                st.metric(
                    "Compilation",
                    "PASS ✅"
                )

            else:

                st.metric(
                    "Compilation",
                    "FAIL ❌"
                )

        # ----------------------------------------------------
        # Correctness
        # ----------------------------------------------------

        with col2:

            st.metric(
                "Correctness",

                f"""
                {result['correctness']:.2%}
                """
            )

        # ----------------------------------------------------
        # Efficiency
        # ----------------------------------------------------

        with col3:

            st.metric(
                "Efficiency",

                f"""
                {result['efficiency']:.4f}
                """
            )

        # ----------------------------------------------------
        # Reward
        # ----------------------------------------------------

        with col4:

            st.metric(
                "Fused Reward",

                f"""
                {result['fused_reward']:.4f}
                """
            )

        st.caption(
            f"Passed "
            f"{result['passed']} / "
            f"{result['total']} test cases."
        )

        if result["error"]:

            with st.expander(
                "Execution details"
            ):

                st.code(
                    result["error"]
                )


    # ========================================================
    # BEST CANDIDATE
    # ========================================================

    best_result = max(
        results,

        key=lambda x:
        x["fused_reward"]
    )

    st.divider()

    st.header(
        "🏆 Highest Reward Candidate"
    )

    st.success(
        f"Candidate "
        f"{best_result['candidate']} "
        f"has the highest fused reward: "
        f"{best_result['fused_reward']:.4f}"
    )

    st.code(
        best_result["code"],
        language="python"
    )


# ============================================================
# ABOUT
# ============================================================

st.divider()

with st.expander(
    "ℹ️ About EffCodeLLM"
):

    st.write(
        """
        **EffCodeLLM** is a reinforcement-learning-based
        code generation system.

        The pipeline consists of:

        **APPS Dataset → SFT → GRPO → DC-GRPO
        → Code Generation**

        For each programming problem, the prototype
        generates five candidate solutions.

        Each candidate can be evaluated using:

        • Compilation

        • Functional Correctness

        • Execution Efficiency

        • Fused Reward

        The candidate with the highest reward is
        displayed as the highest-reward solution.

        The prototype uses the trained DC-GRPO
        model checkpoint.
        """
    )