# LangGraph – Day 1

## What I Learned

Today I started learning **LangGraph**, a Python framework for building and managing stateful AI agent workflows.

### 1. Introduction to LangGraph

- What LangGraph is and why it is used.
- How LangGraph manages complex AI workflows.
- Difference between LangChain and LangGraph.
- When to use LangGraph in AI applications.

### 2. Core Building Blocks

**State**

- State stores shared information between different nodes.
- Used `TypedDict` to define the structure of the state.

**Nodes**

- Nodes are Python functions that perform specific tasks.
- Nodes receive the current state as input.
- Nodes return updates to the state.

**Edges**

- Edges define the execution flow between nodes.
- Connect nodes to determine which node executes next.

### 3. Graph Construction

Learned how to:

- Create a graph using `StateGraph`.
- Register nodes using `add_node()`.
- Connect nodes using `add_edge()`.
- Define the starting point using `START`.
- Define the ending point using `END`.
- Compile the graph using `compile()`.
- Execute the graph using `invoke()`.

### 4. Conditional Routing

Learned how to control workflow execution using `add_conditional_edges()`.

- Created a decision function to evaluate the current state.
- Returned node names as routing decisions.
- Mapped routing decisions to destination nodes.
- Implemented conditional execution based on state values.

### 5. Loops and Cycles

Built a simple number-doubling workflow:

1. Started with an initial number.
2. Doubled the number inside a node.
3. Checked whether the number was less than 100.
4. Repeated the doubling node if the condition was true.
5. Routed execution to the finish node when the condition became false.

### Mini Project: Number Doubling Agent

**Workflow:**

`START → Double → Decision → Double / Finish → END`

Example:

- Initial number: `5`
- Execution: `5 → 10 → 20 → 40 → 80 → 160`
- Final number: `160`

### Key Takeaways

- State maintains shared workflow data.
- Nodes perform individual operations.
- Edges control execution flow.
- Conditional edges enable decision-making.
- Cycles allow nodes to execute repeatedly.
- LangGraph helps build structured and controllable AI workflows.

**Next Learning Goal:** Explore multiple state fields, reducers, LLM integration, and conversational memory.
