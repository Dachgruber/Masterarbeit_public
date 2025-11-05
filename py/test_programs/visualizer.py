from pyvis.network import Network
import pandas as pd
import networkx as nx
import random
'''
Visualizes a graph from manual input or CSV-data using pyvis (visjs). 
'''
class Visualizer:

    def __init__(self,directed):
        # Normally use font_color='black', but #10000000 makes them transparent for cleaner look
        self.net = Network(directed=directed, height='800px', width='100%', bgcolor='#ffffff', font_color='#10000000', select_menu=True, filter_menu=True)
        self.net.inherit_edge_colors(True)
        self.net.force_atlas_2based(gravity=-300)
        self.layout = None

    def _getRandomColour(self,palette = None):
        if palette is None:
            palette = [ '#4C78A8',
                        '#F58518',
                        '#E45756',
                        '#72B7B2',
                        '#54A24B']
        return random.choice(palette)

    # adds a new Node to the Network
    def addNewNode(self,nodeName):
        self.net.add_node(nodeName)

    # adds a new Edge inbetween two Nodes
    def addNewEdge(self,fromNode, toNode):
        self.net.add_edge(fromNode, toNode)

    def loadDefaultNetwork(self,size):
        self.net.add_nodes([str(i) for i in range(size)])
        for i in range (size):
            for e in range (i+1, size):
                self.net.add_edge(i,e, label="hehe")

    # Display the network
    def showNetwork(self):
        self.net.toggle_physics(True)
        self.net.show("default.html", notebook=False)

    def toggleEditMode(self,enabled=True):
        self.net.show_buttons(filter_=['physics'])

    def togglePhysics(self,enabled=True):
        self.net.toggle_physics(enabled)   

    def setLayout(self, form):
        match form:
            case "circle":
                self.layout = 'circle'
            case _:
                self.layout = None

    # loads a network from a csv file
    def loadFromCSV(self,path):
        df = pd.read_csv(path) 
        self.build_network(df)
    
    def build_network(self,df:pd.DataFrame):
        # try to find unique nodes in the csv and add to the network
        # Note: column with indices 0 and 1 should contain the node ids
        unique_nodes = set(df.iloc[:,0]).union(set(df.iloc[:,1]))

        # check, if specific layout is needed
        # if self.layout.equals('circle'):
        #     pass
            # G = nx.

        # use something better than random colours
        for node in unique_nodes:
            if "ls1" in node:
                color = "red"
            elif "ls2" in node:
                color = "green"
            elif "ls3" in node:
                color = "blue"
            else:
                color = "gray"  # default color if no match

            # self.net.add_node(node, label=node, color=self._getRandomColour(), value=1)
            self.net.add_node(node, label=node, color=color, value=1)

        for _, row in df.iterrows():
            self.net.add_edge(row.iloc[0], row.iloc[1], value=row.iloc[2],label=str(row.iloc[2]),arrowStrikethrough = False)


if __name__ == "__main__":
    vis = Visualizer(directed=True)
    # vis.loadDefaultNetwork(10)
    vis.loadFromCSV("example_data.csv")
    vis.toggleEditMode()
    vis.showNetwork()
        