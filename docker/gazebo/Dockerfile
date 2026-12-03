FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y \
    curl \
    lsb-release \
    gnupg \
    ca-certificates \
    python3-pil \
    tmux \
    && rm -rf /var/lib/apt/lists/*

RUN curl https://packages.osrfoundation.org/gazebo.gpg \
    --output /usr/share/keyrings/pkgs-osrf-archive-keyring.gpg

RUN echo "deb [arch=$(dpkg --print-architecture) \
    signed-by=/usr/share/keyrings/pkgs-osrf-archive-keyring.gpg] \
    https://packages.osrfoundation.org/gazebo/ubuntu-stable \
    noble main" \
    > /etc/apt/sources.list.d/gazebo-stable.list

RUN apt-get update && \
    apt-get install -y gz-harmonic && \
    apt-get install -y python3-requests && \
    rm -rf /var/lib/apt/lists/*



CMD ["/bin/bash"]
