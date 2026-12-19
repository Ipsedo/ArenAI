#ifndef ARENAI_AGENT_HOST_EPISODE_SHOOTING_H
#define ARENAI_AGENT_HOST_EPISODE_SHOOTING_H

namespace arenai::agent {

    // totals across every tank of one episode
    struct EpisodeShooting {
        int nb_hits;
        int nb_shells;
    };

}// namespace arenai::agent

#endif// ARENAI_AGENT_HOST_EPISODE_SHOOTING_H
