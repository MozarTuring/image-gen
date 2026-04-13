docker compose -f docker-compose.yml up -d &&
# if project name is not specified, then will use parent dir name by default
# container_name name will be ${_project_name}-vllm-1 if not set container_name in docker-compose.yml
# and note that docker compose treat the container that has same project name and service name as the same container, regardless of the container name

if false; then
    cd /Users/maojingwei/baidu/project/ && source common_tools/meta_script.sh custodian2ferragon image-gen remote_docker_compose

    nvidia-smi
fi
