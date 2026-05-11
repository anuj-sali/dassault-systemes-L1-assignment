#   LOCAL PODMAN SETUP:
podman run -d --name neo4j -p 7474:7474 -p 7687:7687 -e NEO4J_AUTH=neo4j/password neo4j

username: neo4j
password: password

# Cypher: QUERY LANGUAGE FOR neo4j:

CREATE (n : Person {name : "Anuj", age : 30})