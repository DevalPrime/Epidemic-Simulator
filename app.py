"""
Interactive Epidemic Spread Simulator
A web-based SEIR (Susceptible-Exposed-Infected-Recovered) model visualization tool.
"""

import streamlit as st
import networkx as nx
import matplotlib.pyplot as plt
import random
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import io
import time


# Disease presets with realistic parameters
DISEASE_PRESETS = {
    "COVID-19": {
        "p_expose": 0.15,
        "p_infect": 0.50,
        "p_recover": 0.10,
        "p_death": 0.02,
        "description": "Coronavirus (2019-nCoV) - moderate transmission, longer incubation"
    },
    "Influenza (Seasonal Flu)": {
        "p_expose": 0.20,
        "p_infect": 0.60,
        "p_recover": 0.25,
        "p_death": 0.001,
        "description": "Seasonal flu - fast recovery, low mortality"
    },
    "Measles": {
        "p_expose": 0.90,
        "p_infect": 0.80,
        "p_recover": 0.15,
        "p_death": 0.002,
        "description": "Highly contagious, very high R₀"
    },
    "Ebola": {
        "p_expose": 0.25,
        "p_infect": 0.70,
        "p_recover": 0.08,
        "p_death": 0.50,
        "description": "High mortality, slower spread"
    },
    "Common Cold": {
        "p_expose": 0.30,
        "p_infect": 0.70,
        "p_recover": 0.35,
        "p_death": 0.0,
        "description": "High transmission, very fast recovery"
    },
    "Custom": {
        "p_expose": 0.30,
        "p_infect": 0.50,
        "p_recover": 0.10,
        "p_death": 0.01,
        "description": "Use custom parameters"
    }
}


def create_graph(graph_type: str, population_size: int) -> nx.Graph:
    """
    Generate a network graph based on the selected type.
    
    Args:
        graph_type: Type of network ('Random', 'Small-World', 'Scale-Free')
        population_size: Number of nodes in the graph
        
    Returns:
        NetworkX graph object
    """
    if graph_type == "Random Graph (Erdős–Rényi)":
        G = nx.erdos_renyi_graph(population_size, 0.1)
    elif graph_type == "Small-World Network (Watts–Strogatz)":
        G = nx.watts_strogatz_graph(population_size, 4, 0.1)
    elif graph_type == "Scale-Free Network (Barabási–Albert)":
        G = nx.barabasi_albert_graph(population_size, 3)
    elif graph_type == "Community Structure (Clustered)":
        # Create multiple clusters representing households/communities
        G = create_clustered_network(population_size)
    else:
        G = nx.erdos_renyi_graph(population_size, 0.1)
    
    return G


def create_clustered_network(population_size: int) -> nx.Graph:
    """
    Create a network with community structure (households/workplaces).
    
    Args:
        population_size: Total number of nodes
        
    Returns:
        NetworkX graph with clusters
    """
    G = nx.Graph()
    
    # Create clusters (households)
    household_size = 5
    num_households = population_size // household_size
    
    node_id = 0
    households = []
    
    # Create tightly connected households
    for h in range(num_households):
        household = []
        for _ in range(household_size):
            if node_id < population_size:
                household.append(node_id)
                G.add_node(node_id)
                node_id += 1
        
        # Connect all household members (complete graph within household)
        for i in range(len(household)):
            for j in range(i + 1, len(household)):
                G.add_edge(household[i], household[j])
        
        households.append(household)
    
    # Add remaining nodes as single-person households
    while node_id < population_size:
        households.append([node_id])
        G.add_node(node_id)
        node_id += 1
    
    # Create inter-household connections (workplaces, schools, social)
    for _ in range(population_size // 2):
        h1, h2 = random.sample(range(len(households)), 2)
        if households[h1] and households[h2]:
            n1 = random.choice(households[h1])
            n2 = random.choice(households[h2])
            G.add_edge(n1, n2)
    
    return G


def initialize_states(G: nx.Graph) -> Dict[int, str]:
    """
    Initialize node states for the SEIR model.
    All nodes start as Susceptible except one random node (patient zero).
    
    Args:
        G: NetworkX graph
        
    Returns:
        Dictionary mapping node IDs to states ('S', 'E', 'I', or 'R')
    """
    states = {node: 'S' for node in G.nodes()}
    
    # Choose random patient zero (starts as Infected)
    patient_zero = random.choice(list(G.nodes()))
    states[patient_zero] = 'I'
    
    return states


def update_states(
    G: nx.Graph,
    states: Dict[int, str],
    p_expose: float,
    p_infect: float,
    p_recover: float,
    p_death: float = 0.0,
    quarantined: set = None,
    timestep: int = 0,
    waning_period: int = 0,
    recovery_times: Dict[int, int] | None = None,
    variant_enabled: bool = False,
    variant_nodes: set | None = None,
    variant_emergence_timestep: int = 0,
    variant_transmission_multiplier: float = 1.0,
) -> Dict[int, str]:
    """
    Update node states according to SEIRD(+waning) rules.
    
    Rules:
    - Susceptible nodes become Exposed with probability p_expose 
      if at least one neighbor is infected
    - Exposed nodes become Infected with probability p_infect
    - Infected nodes become Recovered with probability p_recover
    - Infected nodes may die with probability p_death
        - Recovered nodes stay Recovered forever unless waning immunity is enabled
            (waning_period > 0) in which case after 'waning_period' timesteps they
            return to Susceptible.
    - Deceased nodes stay deceased
    - Quarantined nodes don't spread infection
    
    Args:
        G: NetworkX graph
        states: Current states dictionary
        p_expose: Exposure probability (S -> E)
        p_infect: Infection probability (E -> I)
        p_recover: Recovery probability (I -> R)
        p_death: Death probability (I -> D)
        quarantined: Set of quarantined node IDs
        timestep: Current simulation timestep (0-indexed)
        waning_period: Timesteps after recovery after which immunity wanes (0 = never)
        recovery_times: Dict mapping node -> timestep when it recovered
        
    Returns:
        Updated states dictionary
    """
    if quarantined is None:
        quarantined = set()
    if recovery_times is None:
        recovery_times = {}
    if variant_nodes is None:
        variant_nodes = set()

    new_states = states.copy()
    
    for node in G.nodes():
        if states[node] == 'S':
            # Evaluate neighbors for infection pressure, distinguish variant sources
            neighbors = list(G.neighbors(node))
            infected_normal = False
            infected_variant = False
            for n in neighbors:
                if states[n] == 'I' and n not in quarantined:
                    if variant_enabled and n in variant_nodes:
                        infected_variant = True
                    else:
                        infected_normal = True

            effective_p_expose = p_expose
            if variant_enabled and timestep >= variant_emergence_timestep and infected_variant:
                # Variant exerts higher transmission pressure
                effective_p_expose = min(1.0, p_expose * variant_transmission_multiplier)

            if (infected_normal or infected_variant) and random.random() < effective_p_expose:
                new_states[node] = 'E'
        
        elif states[node] == 'E':
            # Exposed nodes become infected
            if random.random() < p_infect:
                new_states[node] = 'I'
                # Assign variant status based on presence of variant-infected neighbors
                if variant_enabled and timestep >= variant_emergence_timestep:
                    neighbors = list(G.neighbors(node))
                    if any((states[n] == 'I' and n in variant_nodes) for n in neighbors):
                        variant_nodes.add(node)
                    # Seed variant if none exists yet (first emergence)
                    elif len(variant_nodes) == 0:
                        variant_nodes.add(node)
        
        elif states[node] == 'I':
            # Infected nodes may die or recover
            rand_val = random.random()
            if rand_val < p_death:
                new_states[node] = 'D'  # Death
            elif rand_val < p_death + p_recover:
                new_states[node] = 'R'  # Recovery
                recovery_times[node] = timestep  # record recovery timestep

        elif states[node] == 'R':
            # Check for waning immunity
            if waning_period > 0 and node in recovery_times:
                if timestep - recovery_times[node] >= waning_period:
                    new_states[node] = 'S'
                    del recovery_times[node]
        # Deceased nodes stay deceased
    
    return new_states


def draw_graph(G: nx.Graph, states: Dict[int, str], pos: Dict, 
               quarantined: set = None, vaccinated: set = None,
               show_degree_size: bool = False) -> plt.Figure:
    """
    Draw the network graph with color-coded nodes based on their states.
    
    Colors:
    - Susceptible (S): Blue
    - Exposed (E): Yellow
    - Infected (I): Red
    - Recovered (R): Green
    - Deceased (D): Black
    
    Args:
        G: NetworkX graph
        states: Current states dictionary
        pos: Node positions for consistent layout
        quarantined: Set of quarantined node IDs
        vaccinated: Set of vaccinated node IDs
        show_degree_size: If True, node size reflects degree (super-spreaders)
        
    Returns:
        Matplotlib figure object
    """
    if quarantined is None:
        quarantined = set()
    if vaccinated is None:
        vaccinated = set()
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Color mapping (variant infected highlighted purple)
    color_map = {
        'S': '#3498db',  # Blue
        'E': '#f39c12',  # Yellow/Orange
        'I': '#e74c3c',  # Red
        'R': '#2ecc71',  # Green
        'D': '#34495e'   # Dark Gray (Deceased)
    }
    # Variant node overlay if stored in session state
    variant_nodes = st.session_state.get('variant_nodes', set())
    node_colors = []
    for node in G.nodes():
        base_color = color_map[states[node]]
        if states[node] == 'I' and node in variant_nodes:
            base_color = '#8e44ad'  # Purple for variant infected
        node_colors.append(base_color)
    
    # Calculate node sizes
    if show_degree_size:
        degrees = dict(G.degree())
        node_sizes = [100 + degrees[node] * 50 for node in G.nodes()]
    else:
        node_sizes = 300
    
    # Draw the graph
    nx.draw(G, pos, node_color=node_colors, with_labels=False,
            node_size=node_sizes, edge_color='#95a5a6', width=1.5, 
            alpha=0.9, ax=ax)
    
    # Highlight quarantined nodes with thicker border
    if quarantined:
        quar_sizes = [100 + degrees[n] * 50 for n in quarantined] if show_degree_size else 300
        nx.draw_networkx_nodes(G, pos, nodelist=list(quarantined),
                              node_color=[color_map[states[n]] for n in quarantined],
                              node_size=quar_sizes, linewidths=3, 
                              edgecolors='black', ax=ax)
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#3498db', label='Susceptible'),
        Patch(facecolor='#f39c12', label='Exposed'),
        Patch(facecolor='#e74c3c', label='Infected (Original)'),
        Patch(facecolor='#8e44ad', label='Infected (Variant)'),
        Patch(facecolor='#2ecc71', label='Recovered'),
        Patch(facecolor='#34495e', label='Deceased')
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=10)
    ax.set_title('Epidemic Spread Network', fontsize=14, fontweight='bold')
    ax.axis('off')
    
    plt.tight_layout()
    return fig


def count_states(states: Dict[int, str]) -> Tuple[int, int, int, int, int]:
    """
    Count the number of nodes in each state.
    
    Args:
        states: Current states dictionary
        
    Returns:
        Tuple of (susceptible, exposed, infected, recovered, deceased)
    """
    s_count = sum(1 for state in states.values() if state == 'S')
    e_count = sum(1 for state in states.values() if state == 'E')
    i_count = sum(1 for state in states.values() if state == 'I')
    r_count = sum(1 for state in states.values() if state == 'R')
    d_count = sum(1 for state in states.values() if state == 'D')
    
    return s_count, e_count, i_count, r_count, d_count


def plot_epidemic_curve(history: List[Tuple[int, int, int, int, int]], 
                        peak_day: int = None) -> plt.Figure:
    """
    Plot the S, E, I, R, D curves over time.
    
    Args:
        history: List of (S, E, I, R, D) counts for each timestep
        peak_day: Optional timestep where infections peaked
        
    Returns:
        Matplotlib figure object
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    timesteps = range(len(history))
    s_counts = [h[0] for h in history]
    e_counts = [h[1] for h in history]
    i_counts = [h[2] for h in history]
    r_counts = [h[3] for h in history]
    d_counts = [h[4] for h in history]
    
    ax.plot(timesteps, s_counts, label='Susceptible', color='#3498db', linewidth=2.5)
    ax.plot(timesteps, e_counts, label='Exposed', color='#f39c12', linewidth=2.5)
    ax.plot(timesteps, i_counts, label='Infected', color='#e74c3c', linewidth=2.5)
    ax.plot(timesteps, r_counts, label='Recovered', color='#2ecc71', linewidth=2.5)
    ax.plot(timesteps, d_counts, label='Deceased', color='#34495e', linewidth=2.5, linestyle='--')
    
    # Mark peak infection day
    if peak_day is not None:
        ax.axvline(x=peak_day, color='red', linestyle='--', alpha=0.5, linewidth=2)
        ax.text(peak_day, max(i_counts), f' Peak (Day {peak_day})', 
                verticalalignment='top', fontsize=9, color='red')
    
    ax.set_xlabel('Timestep', fontsize=12, fontweight='bold')
    ax.set_ylabel('Number of Individuals', fontsize=12, fontweight='bold')
    ax.set_title('SEIRD Epidemic Curve', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=11)
    ax.grid(True, alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    return fig


def calculate_r0(G: nx.Graph, p_expose: float, p_recover: float) -> float:
    """
    Estimate the basic reproduction number (R₀) for the network.
    
    R₀ ≈ (average_degree) × (transmission_probability) / (recovery_probability)
    
    Args:
        G: NetworkX graph
        p_expose: Exposure/transmission probability
        p_recover: Recovery probability
        
    Returns:
        Estimated R₀ value
    """
    if p_recover == 0:
        return float('inf')
    
    avg_degree = sum(dict(G.degree()).values()) / G.number_of_nodes()
    r0 = avg_degree * p_expose / p_recover
    
    return r0


def simulate(
    G: nx.Graph,
    initial_states: Dict[int, str],
    p_expose: float,
    p_infect: float,
    p_recover: float,
    p_death: float,
    steps: int,
    quarantined: set = None,
    waning_period: int = 0,
    variant_enabled: bool = False,
    variant_emergence_timestep: int = 0,
    variant_transmission_multiplier: float = 1.0,
) -> Tuple[List[Dict[int, str]], List[Tuple[int, int, int, int, int]], Dict[int, int]]:
    """
    Run the epidemic simulation for the specified number of steps.
    
    Args:
        G: NetworkX graph
        initial_states: Initial states dictionary
        p_expose: Exposure probability (S -> E)
        p_infect: Infection probability (E -> I)
        p_recover: Recovery probability (I -> R)
        p_death: Death probability (I -> D)
        steps: Number of simulation steps
        quarantined: Set of quarantined node IDs
        waning_period: Timesteps after recovery after which immunity wanes (0 = never)
        
    Returns:
        Tuple of (states_history, counts_history, recovery_times)
    """
    if quarantined is None:
        quarantined = set()

    states = initial_states.copy()
    states_history = [states.copy()]
    counts_history = [count_states(states)]
    recovery_times: Dict[int, int] = {}

    variant_nodes: set = set()

    for t in range(1, steps + 1):
        states = update_states(
            G,
            states,
            p_expose,
            p_infect,
            p_recover,
            p_death,
            quarantined,
            timestep=t,
            waning_period=waning_period,
            recovery_times=recovery_times,
            variant_enabled=variant_enabled,
            variant_nodes=variant_nodes,
            variant_emergence_timestep=variant_emergence_timestep,
            variant_transmission_multiplier=variant_transmission_multiplier,
        )
        states_history.append(states.copy())
        counts_history.append(count_states(states))

    return states_history, counts_history, recovery_times


def export_data_to_csv(counts_history: List[Tuple[int, int, int, int, int]]) -> str:
    """
    Convert simulation data to CSV format.
    
    Args:
        counts_history: List of (S, E, I, R, D) counts for each timestep
        
    Returns:
        CSV string
    """
    df = pd.DataFrame(counts_history, columns=['Susceptible', 'Exposed', 'Infected', 'Recovered', 'Deceased'])
    df.insert(0, 'Timestep', range(len(counts_history)))
    
    csv_buffer = io.StringIO()
    df.to_csv(csv_buffer, index=False)
    return csv_buffer.getvalue()


def calculate_statistics(counts_history: List[Tuple[int, int, int, int, int]], 
                         population_size: int) -> Dict[str, any]:
    """
    Calculate epidemic statistics.
    
    Args:
        counts_history: List of (S, E, I, R, D) counts for each timestep
        population_size: Total population size
        
    Returns:
        Dictionary with statistics
    """
    i_counts = [h[2] for h in counts_history]
    r_counts = [h[3] for h in counts_history]
    d_counts = [h[4] for h in counts_history]
    
    peak_infections = max(i_counts)
    peak_day = i_counts.index(peak_infections)
    final_recovered = r_counts[-1]
    final_deceased = d_counts[-1]
    total_affected = final_recovered + final_deceased
    attack_rate = (total_affected / population_size) * 100 if population_size > 0 else 0
    mortality_rate = (final_deceased / total_affected) * 100 if total_affected > 0 else 0
    
    return {
        'peak_infections': peak_infections,
        'peak_day': peak_day,
        'attack_rate': attack_rate,
        'final_recovered': final_recovered,
        'final_deceased': final_deceased,
        'mortality_rate': mortality_rate
    }


def perform_contact_tracing(G: nx.Graph, states: Dict[int, str], 
                            quarantined: set) -> set:
    """
    Identify and quarantine contacts of infected individuals.
    
    Args:
        G: NetworkX graph
        states: Current states dictionary
        quarantined: Existing quarantined set
        
    Returns:
        Updated quarantined set
    """
    newly_quarantined = set()
    
    # Find all infected individuals
    infected = [n for n in G.nodes() if states[n] == 'I']
    
    # Quarantine their exposed/susceptible neighbors
    for infected_node in infected:
        neighbors = list(G.neighbors(infected_node))
        for neighbor in neighbors:
            if states[neighbor] in ['S', 'E'] and neighbor not in quarantined:
                newly_quarantined.add(neighbor)
    
    return quarantined.union(newly_quarantined)


def main():
    """
    Main Streamlit application function.
    """
    st.set_page_config(page_title="Epidemic Spread Simulator", layout="wide")
    
    # Title and description
    st.title("🦠 Interactive Epidemic Spread Simulator")
    st.markdown("""
    Visualize how diseases spread through a population using the **SEIRD Model** 
    (Susceptible-Exposed-Infected-Recovered-Deceased). Adjust parameters and test interventions!
    """)
    
    # Sidebar controls
    st.sidebar.header("⚙️ Simulation Parameters")
    
    # Disease preset selector
    st.sidebar.subheader("🦠 Disease Preset")
    preset_name = st.sidebar.selectbox(
        "Select Disease Type",
        options=list(DISEASE_PRESETS.keys()),
        help="Choose a realistic disease profile or custom parameters"
    )
    
    preset = DISEASE_PRESETS[preset_name]
    st.sidebar.caption(f"ℹ️ {preset['description']}")
    st.sidebar.markdown("---")
    
    # Population size
    population_size = st.sidebar.slider(
        "Population Size",
        min_value=20,
        max_value=200,
        value=50,
        step=10,
        help="Number of individuals in the population"
    )
    
    # Allow custom parameters if "Custom" is selected
    if preset_name == "Custom":
        p_expose = st.sidebar.slider(
            "Exposure Probability",
            min_value=0.0,
            max_value=1.0,
            value=preset['p_expose'],
            step=0.05,
            help="Probability that a susceptible individual becomes exposed when in contact with infected"
        )
        
        p_infect = st.sidebar.slider(
            "Infection Probability (E→I)",
            min_value=0.0,
            max_value=1.0,
            value=preset['p_infect'],
            step=0.05,
            help="Probability that an exposed individual becomes infected"
        )
        
        p_recover = st.sidebar.slider(
            "Recovery Probability",
            min_value=0.0,
            max_value=1.0,
            value=preset['p_recover'],
            step=0.05,
            help="Probability that an infected individual recovers"
        )
        
        p_death = st.sidebar.slider(
            "Death Probability",
            min_value=0.0,
            max_value=1.0,
            value=preset['p_death'],
            step=0.01,
            help="Probability that an infected individual dies"
        )
    else:
        # Use preset values
        p_expose = preset['p_expose']
        p_infect = preset['p_infect']
        p_recover = preset['p_recover']
        p_death = preset['p_death']
        
        # Display preset values (read-only)
        st.sidebar.metric("Exposure Rate", f"{p_expose:.2f}")
        st.sidebar.metric("Infection Rate", f"{p_infect:.2f}")
        st.sidebar.metric("Recovery Rate", f"{p_recover:.2f}")
        st.sidebar.metric("Death Rate", f"{p_death:.3f}")
    
    # Simulation steps & waning immunity
    sim_steps = st.sidebar.slider(
        "Simulation Steps",
        min_value=10,
        max_value=200,
        value=50,
        step=10,
        help="Number of timesteps to simulate"
    )
    waning_period = st.sidebar.slider(
        "Immunity Waning Period (timesteps)",
        min_value=0,
        max_value=200,
        value=0,
        step=10,
        help="After how many timesteps recovered individuals lose immunity (0 = never)"
    )
    
    # Network type
    graph_type = st.sidebar.selectbox(
        "Network Type",
        options=[
            "Random Graph (Erdős–Rényi)",
            "Small-World Network (Watts–Strogatz)",
            "Scale-Free Network (Barabási–Albert)",
            "Community Structure (Clustered)"
        ],
        help="Choose the type of contact network structure"
    )
    
    # Visualization options
    show_super_spreaders = st.sidebar.checkbox(
        "Show Super-Spreaders (Node Size by Degree)",
        value=False,
        help="Larger nodes = more connections (potential super-spreaders)"
    )

    # Variant controls
    st.sidebar.subheader("🧬 Variant Emergence")
    variant_enabled = st.sidebar.checkbox(
        "Enable Variant",
        value=False,
        help="Introduce a higher-transmission variant after a chosen timestep"
    )
    if variant_enabled:
        variant_emergence_timestep = st.sidebar.slider(
            "Variant Emergence Timestep",
            min_value=0,
            max_value=sim_steps,
            value=int(sim_steps * 0.3),
            step=1,
            help="When the variant begins to appear"
        )
        variant_transmission_multiplier = st.sidebar.slider(
            "Variant Transmission Multiplier",
            min_value=1.0,
            max_value=3.0,
            value=1.5,
            step=0.1,
            help="Factor by which variant increases exposure risk"
        )
    else:
        variant_emergence_timestep = 0
        variant_transmission_multiplier = 1.0
    
    st.sidebar.markdown("---")
    
    # Action buttons
    col1, col2 = st.sidebar.columns(2)
    run_button = col1.button("▶️ Run Simulation", use_container_width=True)
    reset_button = col2.button("🔄 Reset", use_container_width=True)
    
    # Initialize session state
    if 'graph' not in st.session_state or reset_button:
        st.session_state.graph = create_graph(graph_type, population_size)
        st.session_state.pos = nx.spring_layout(st.session_state.graph, seed=42)
        st.session_state.initial_states = initialize_states(st.session_state.graph)
        st.session_state.simulation_run = False
        st.session_state.states_history = None
        st.session_state.counts_history = None
        st.session_state.quarantined = set()
        st.session_state.vaccinated = set()
        st.session_state.current_timestep = 0
        st.session_state.is_playing = False
    
    # Update graph if parameters changed
    if (not hasattr(st.session_state, 'last_graph_type') or 
        st.session_state.last_graph_type != graph_type or
        not hasattr(st.session_state, 'last_pop_size') or
        st.session_state.last_pop_size != population_size):
        
        st.session_state.graph = create_graph(graph_type, population_size)
        st.session_state.pos = nx.spring_layout(st.session_state.graph, seed=42)
        st.session_state.initial_states = initialize_states(st.session_state.graph)
        st.session_state.last_graph_type = graph_type
        st.session_state.last_pop_size = population_size
        st.session_state.simulation_run = False
        st.session_state.quarantined = set()
        st.session_state.vaccinated = set()
    
    # Calculate and display R₀
    r0 = calculate_r0(st.session_state.graph, p_expose, p_recover)
    st.sidebar.markdown("---")
    st.sidebar.metric("📊 Basic Reproduction Number (R₀)", f"{r0:.2f}",
                     help="Average number of secondary infections from one infected individual")
    
    # Intervention controls
    st.sidebar.markdown("---")
    st.sidebar.subheader("🛡️ Interventions")
    
    col1, col2 = st.sidebar.columns(2)
    
    # Vaccination
    num_vaccinate = col1.number_input("Vaccinate (count)", min_value=0, max_value=population_size, 
                                      value=0, step=5, key="vacc_input")
    if col1.button("💉 Vaccinate", use_container_width=True):
        if st.session_state.simulation_run and st.session_state.states_history:
            current_states = st.session_state.states_history[st.session_state.current_timestep]
            susceptible = [n for n in st.session_state.graph.nodes() 
                          if current_states[n] == 'S' and n not in st.session_state.vaccinated]
            to_vaccinate = min(num_vaccinate, len(susceptible))
            if to_vaccinate > 0:
                vaccinated_nodes = random.sample(susceptible, to_vaccinate)
                for node in vaccinated_nodes:
                    current_states[node] = 'R'
                    st.session_state.vaccinated.add(node)
                st.session_state.states_history[st.session_state.current_timestep] = current_states
                st.session_state.counts_history[st.session_state.current_timestep] = count_states(current_states)
                st.success(f"✅ Vaccinated {to_vaccinate} individuals!")
                st.rerun()
    
    # Quarantine
    num_quarantine = col2.number_input("Quarantine (count)", min_value=0, max_value=population_size,
                                       value=0, step=5, key="quar_input")
    if col2.button("🏥 Quarantine", use_container_width=True):
        if st.session_state.simulation_run and st.session_state.states_history:
            current_states = st.session_state.states_history[st.session_state.current_timestep]
            infected = [n for n in st.session_state.graph.nodes() 
                       if current_states[n] == 'I' and n not in st.session_state.quarantined]
            to_quarantine = min(num_quarantine, len(infected))
            if to_quarantine > 0:
                quarantined_nodes = random.sample(infected, to_quarantine)
                st.session_state.quarantined.update(quarantined_nodes)
                st.success(f"✅ Quarantined {to_quarantine} infected individuals!")
                st.rerun()
    
    # Contact Tracing
    if st.sidebar.button("🔍 Contact Tracing", use_container_width=True,
                        help="Automatically quarantine contacts of infected individuals"):
        if st.session_state.simulation_run and st.session_state.states_history:
            current_states = st.session_state.states_history[st.session_state.current_timestep]
            old_count = len(st.session_state.quarantined)
            st.session_state.quarantined = perform_contact_tracing(
                st.session_state.graph, current_states, st.session_state.quarantined
            )
            new_count = len(st.session_state.quarantined) - old_count
            if new_count > 0:
                st.success(f"✅ Contact tracing: {new_count} new individuals quarantined!")
                st.rerun()
            else:
                st.info("ℹ️ No new contacts to quarantine")
    
    st.sidebar.info(f"📊 Quarantined: {len(st.session_state.quarantined)}")
    st.sidebar.info(f"💉 Vaccinated: {len(st.session_state.vaccinated)}")
    
    # Run simulation
    if run_button:
        with st.spinner("Running simulation..."):
            states_history, counts_history, recovery_times = simulate(
                st.session_state.graph,
                st.session_state.initial_states,
                p_expose,
                p_infect,
                p_recover,
                p_death,
                sim_steps,
                st.session_state.quarantined,
                waning_period,
                variant_enabled=variant_enabled,
                variant_emergence_timestep=variant_emergence_timestep,
                variant_transmission_multiplier=variant_transmission_multiplier,
            )
            st.session_state.states_history = states_history
            st.session_state.counts_history = counts_history
            st.session_state.recovery_times = recovery_times
            # Capture variant infected nodes from final timestep (aggregate during update via session)
            # We reconstruct by scanning states for nodes infected where purple would apply.
            if variant_enabled:
                # Determine variant nodes by heuristic: nodes that became infected at or after emergence and are still infected
                variant_nodes = set()
                for t, states in enumerate(states_history):
                    if t >= variant_emergence_timestep:
                        for n, s in states.items():
                            if s == 'I':
                                # Rough inclusion; actual tracking handled during update_states via st.session_state.variant_nodes if present
                                variant_nodes.add(n)
                st.session_state.variant_nodes = variant_nodes
            else:
                st.session_state.variant_nodes = set()
            st.session_state.simulation_run = True
            st.session_state.current_timestep = 0
    
    # Display results
    if st.session_state.simulation_run and st.session_state.states_history:
        st.markdown("---")
        st.subheader("📊 Simulation Results")
        
        # Calculate statistics
        stats = calculate_statistics(st.session_state.counts_history, population_size)
        
        # Display key statistics
        stat_col1, stat_col2, stat_col3, stat_col4, stat_col5 = st.columns(5)
        stat_col1.metric("🎯 Attack Rate", f"{stats['attack_rate']:.1f}%",
                        help="Percentage of population that got infected")
        stat_col2.metric("📈 Peak Infections", stats['peak_infections'],
                        help="Maximum number of infected at one time")
        stat_col3.metric("📅 Peak Day", stats['peak_day'],
                        help="Day when infections peaked")
        stat_col4.metric("✅ Recovered", stats['final_recovered'],
                        help="Total recovered individuals")
        stat_col5.metric("💀 Deaths", stats['final_deceased'],
                        delta=f"{stats['mortality_rate']:.1f}% mortality" if stats['final_deceased'] > 0 else None,
                        delta_color="inverse",
                        help="Total deaths and case fatality rate")
        
        # Playback controls
        st.markdown("### ⏯️ Playback Controls")
        control_cols = st.columns([1, 1, 1, 1, 6])
        
        if control_cols[0].button("⏮️ First"):
            st.session_state.current_timestep = 0
            st.rerun()
        
        if control_cols[1].button("◀️ Prev"):
            if st.session_state.current_timestep > 0:
                st.session_state.current_timestep -= 1
                st.rerun()
        
        if control_cols[2].button("▶️ Next"):
            if st.session_state.current_timestep < len(st.session_state.states_history) - 1:
                st.session_state.current_timestep += 1
                st.rerun()
        
        if control_cols[3].button("⏭️ Last"):
            st.session_state.current_timestep = len(st.session_state.states_history) - 1
            st.rerun()
        
        # Animation control slider
        st.session_state.current_timestep = st.slider(
            "Timestep",
            min_value=0,
            max_value=len(st.session_state.states_history) - 1,
            value=st.session_state.current_timestep,
            help="Slide to see the network at different timesteps"
        )
        
        # Display current counts
        s_count, e_count, i_count, r_count, d_count = st.session_state.counts_history[st.session_state.current_timestep]
        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("🔵 Susceptible", s_count)
        col2.metric("🟡 Exposed", e_count)
        col3.metric("🔴 Infected", i_count)
        col4.metric("🟢 Recovered", r_count)
        col5.metric("⚫ Deceased", d_count)
        
        # Network visualization at selected timestep
        st.markdown("### Network State")
        current_states = st.session_state.states_history[st.session_state.current_timestep]
        fig_network = draw_graph(st.session_state.graph, current_states, st.session_state.pos,
                                st.session_state.quarantined, st.session_state.vaccinated,
                                show_super_spreaders)
        st.pyplot(fig_network)
        plt.close(fig_network)
        
        # Epidemic curve
        st.markdown("### Epidemic Curve")
        fig_curve = plot_epidemic_curve(st.session_state.counts_history, stats['peak_day'])
        st.pyplot(fig_curve)
        plt.close(fig_curve)
        
        # Export data button
        st.markdown("### 📥 Export Data")
        csv_data = export_data_to_csv(st.session_state.counts_history)
        st.download_button(
            label="Download CSV",
            data=csv_data,
            file_name=f"epidemic_simulation_{preset_name.replace(' ', '_')}.csv",
            mime="text/csv",
            help="Download the S-E-I-R-D time series data"
        )
        
    else:
        # Show initial state
        st.markdown("---")
        st.subheader("🔬 Initial Network State")
        st.info("👆 Click **Run Simulation** to start the epidemic spread simulation!")
        
        # Display initial counts
        s_count, e_count, i_count, r_count, d_count = count_states(st.session_state.initial_states)
        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("🔵 Susceptible", s_count)
        col2.metric("🟡 Exposed", e_count)
        col3.metric("🔴 Infected", i_count)
        col4.metric("🟢 Recovered", r_count)
        col5.metric("⚫ Deceased", d_count)
        
        # Show initial network
        fig_initial = draw_graph(
            st.session_state.graph,
            st.session_state.initial_states,
            st.session_state.pos
        )
        st.pyplot(fig_initial)
        plt.close(fig_initial)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #7f8c8d;'>
        Built with Python, Streamlit, NetworkX, and Matplotlib | SEIRD Epidemic Model with Interventions
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
