
import html

from pathlib import Path

import networkx as nx

from pyvis.network import Network


ENTITY_COLORS = {

    "PARAMETER": "#A78BFA",

    "PHENOMENON": "#FBBF24",

    "LOCATION": "#60A5FA",

    "ORGANIZATION": "#34D399",

    "SPECIES": "#F472B6",

    "PERSON": "#FB923C",

    "MEASUREMENT": "#22D3EE",

    "DATE": "#94A3B8",

    "MISCELLANEOUS": "#D1D5DB"
}


def visualize_graph(
    kg,
    output_path,
    max_nodes=150,
    include_isolates=False
):

    if max_nodes <= 0:
        raise ValueError(
            "max_nodes must be positive."
        )

    graph = kg.graph

    ranked_nodes = sorted(

        graph.nodes(),

        key=lambda node: (
            -graph.degree(node),
            node
        )
    )

    selected = [

        node

        for node in ranked_nodes

        if include_isolates
        or graph.degree(node) > 0
    ][:max_nodes]

    subgraph = graph.subgraph(selected)

    net = Network(

        height="800px",

        width="100%",

        directed=True,

        bgcolor="#FFFFFF",

        font_color="#1F2937",

        cdn_resources="in_line"
    )

    for node, data in subgraph.nodes(
        data=True
    ):

        entity_type = data.get(
            "entity_type",
            "UNKNOWN"
        )

        canonical = data.get(
            "canonical",
            node
        )

        label = canonical.replace("_", " ")

        if entity_type == "MEASUREMENT":

            label = (
                f"{data.get('operator', '=')} "
                f"{data.get('value')} "
                f"{data.get('unit')}"
            )

        tooltip = (

            f"Entity: {html.escape(node)}<br>"

            f"Type: {html.escape(entity_type)}<br>"

            f"Degree: {graph.degree(node)}<br>"

            f"Mentions: "
            f"{len(data.get('mentions', []))}"
        )

        net.add_node(

            node,

            label=label,

            title=tooltip,

            color=ENTITY_COLORS.get(
                entity_type,
                "#D1D5DB"
            ),

            size=12 + min(
                graph.degree(node),
                25
            )
        )

    for subject, object_id, key, data in (
        subgraph.edges(
            keys=True,
            data=True
        )
    ):

        predicate = data["predicate"]

        negated = data.get("negated")

        modality = data.get("modality")

        if negated is True:

            color = "#DC2626"

        elif modality == "possible":

            color = "#D97706"

        else:

            color = "#64748B"

        tooltip = (

            f"Predicate: "
            f"{html.escape(predicate)}<br>"

            f"Source: "
            f"{html.escape(str(data.get('source')))}<br>"

            f"Evidence: "
            f"{html.escape(str(data.get('evidence')))}<br>"

            f"Verification: "
            f"{html.escape(str(data.get('verification_status')))}"
        )

        net.add_edge(

            subject,

            object_id,

            label=predicate,

            title=tooltip,

            color=color,

            arrows="to",

            dashes=(
                negated is True
                or modality == "possible"
            )
        )

    net.barnes_hut(

        gravity=-3000,

        central_gravity=0.3,

        spring_length=180,

        spring_strength=0.04,

        damping=0.15
    )

    net.show_buttons(
        filter_=["physics"]
    )

    output_path = Path(output_path)

    output_path.parent.mkdir(

        parents=True,

        exist_ok=True
    )

    html_content = net.generate_html(
    notebook=False
  )

    output_path.write_text(
      html_content,
      encoding="utf-8"
    )

    return {

        "visualized_nodes": (
            subgraph.number_of_nodes()
        ),

        "visualized_edges": (
            subgraph.number_of_edges()
        ),

        "output": str(output_path)
    }
