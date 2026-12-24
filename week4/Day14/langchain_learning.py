from typing import TypedDict
from langgraph.graph  import START ,END ,StateGraph

class AgentState(TypedDict):
    number : int
  
def double(state:AgentState) ->dict:
    
    data = state["number"]
    
    newnumber = data *2
    
    print("Original Number is ",data,"double of Original Number is ",newnumber)  
    
    return {"number":newnumber}
 

def retrieve(state:AgentState) ->dict:
    
    fetced_number = state["number"]
    
    print("number is ",fetced_number)
    
    return { "number":fetced_number}


def decision(state:AgentState) ->str:
    
    if state["number"] < 100:
        return "double"
    
    else:
        return "finish"


#create graph    

graph_builder = StateGraph(AgentState)

#Register node 

graph_builder.add_node("double",double)
graph_builder.add_node("finish",retrieve)

#define executoin flow

graph_builder.add_edge(START,"double")



#setting entry point
# graph_builder.set_entry_point("double")

#conditions
graph_builder.add_conditional_edges(
    "double",
    decision,
    {"double":"double","finish":"finish"}
)

#finish ke badh graph end

graph_builder.add_edge("finish",END)

# Compile graph
graph = graph_builder.compile()


if __name__ == "__main__":
    result =  graph.invoke({"number":5,"log":""})
    
    print("FINAL RESULT IS:",result)
     
    
print(__name__)
    

    