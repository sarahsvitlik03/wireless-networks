"""A small, reproducible simulation of a packet-processing access point.

This models queues and packet processing only. It does not create a real Wi-Fi
network or simulate radio signals, collisions, retransmissions, or 802.11 rules.
"""

from collections import deque
from dataclasses import dataclass
import random


@dataclass
class Packet:
    source: int
    size_bytes: int
    arrival_time: float
    drop_roll: float


@dataclass
class Scenario:
    name: str
    devices: int
    packets_per_second_per_device: float


SCENARIOS = [
    Scenario("Light", 3, 4),
    Scenario("Moderate", 8, 8),
    Scenario("Heavy", 16, 15),
]

SIMULATION_SECONDS = 10
PROCESSING_MBPS = 1.5
MAX_WAITING_PACKETS = 40
EARLY_DROP_THRESHOLD = 20
EARLY_DROP_MAX_PROBABILITY = 0.5
RANDOM_SEED = 42


def generate_traffic(scenario, rng):
    """Generate one shared packet-arrival list for both queue policies."""
    packets = []
    for device in range(1, scenario.devices + 1):
        time = 0.0
        while True:
            # Exponential gaps model random packet generation at a set average rate.
            time += rng.expovariate(scenario.packets_per_second_per_device)
            if time >= SIMULATION_SECONDS:
                break
            packets.append(
                Packet(
                    source=device,
                    size_bytes=rng.randint(500, 1500),
                    arrival_time=time,
                    drop_roll=rng.random(),
                )
            )
    return sorted(packets, key=lambda packet: packet.arrival_time)


def simulate(packets, improved=False):
    """Run a single-server access point with a finite waiting queue."""
    completion_times = deque()
    admitted = deque()
    dropped = 0
    delivered_latencies = []
    delivered_bytes = 0

    for packet in packets:
        # Remove work that finished before this packet arrived.
        while completion_times and completion_times[0] <= packet.arrival_time:
            completion_times.popleft()
            completed_packet, completion_time = admitted.popleft()
            delivered_latencies.append(completion_time - completed_packet.arrival_time)
            delivered_bytes += completed_packet.size_bytes

        # The first remaining packet may be in service; the rest are waiting.
        waiting = len(completion_times) - (1 if completion_times else 0)

        if improved and waiting >= EARLY_DROP_THRESHOLD:
            # Increase the early-drop chance from zero at the threshold to the
            # configured maximum when the queue reaches its capacity.
            congestion = (waiting - EARLY_DROP_THRESHOLD + 1) / (
                MAX_WAITING_PACKETS - EARLY_DROP_THRESHOLD
            )
            drop_probability = min(
                EARLY_DROP_MAX_PROBABILITY, congestion * EARLY_DROP_MAX_PROBABILITY
            )
            if packet.drop_roll < drop_probability:
                dropped += 1
                continue

        if waiting >= MAX_WAITING_PACKETS:
            dropped += 1
            continue

        service_seconds = packet.size_bytes * 8 / (PROCESSING_MBPS * 1_000_000)
        start_time = max(packet.arrival_time, completion_times[-1] if completion_times else 0)
        completion_time = start_time + service_seconds
        completion_times.append(completion_time)
        admitted.append((packet, completion_time))

    pending_at_end = 0
    for packet, completion_time in admitted:
        if completion_time <= SIMULATION_SECONDS:
            delivered_latencies.append(completion_time - packet.arrival_time)
            delivered_bytes += packet.size_bytes
        else:
            pending_at_end += 1

    sent = len(packets)
    delivered = len(delivered_latencies)
    packet_loss_percent = (dropped / sent * 100) if sent else 0.0
    average_latency = (
        sum(delivered_latencies) / len(delivered_latencies) if delivered_latencies else 0.0
    )
    throughput_mbps = delivered_bytes * 8 / SIMULATION_SECONDS / 1_000_000

    return {
        "sent": sent,
        "delivered": delivered,
        "dropped": dropped,
        "pending": pending_at_end,
        "loss_percent": packet_loss_percent,
        "average_latency": average_latency,
        "throughput_mbps": throughput_mbps,
    }


def print_results(scenario, basic, improved):
    print(f"\n{scenario.name} traffic ({scenario.devices} devices)")
    print("Configuration  Sent  Delivered  Dropped  Pending  Loss %  Avg latency (ms)  Throughput (Mbps)")
    for name, result in (("Basic FIFO", basic), ("Improved", improved)):
        print(
            f"{name:<14} {result['sent']:>4}  {result['delivered']:>9}  "
            f"{result['dropped']:>7}  {result['pending']:>7}  "
            f"{result['loss_percent']:>6.2f}  {result['average_latency'] * 1000:>16.2f}  "
            f"{result['throughput_mbps']:>16.3f}"
        )


def main():
    for index, scenario in enumerate(SCENARIOS):
        # Each scenario gets repeatable packet arrivals. Both configurations
        # receive the very same packets, sizes, timestamps, and drop rolls.
        traffic = generate_traffic(scenario, random.Random(RANDOM_SEED + index))
        basic = simulate(traffic, improved=False)
        improved = simulate(traffic, improved=True)
        print_results(scenario, basic, improved)

    print("\nAssumptions: the access point is one processor with a 1.5 Mbps service rate;")
    print("packet sizes are 500–1500 bytes; the buffer holds 40 waiting packets.")
    print("Pending packets have not completed by 10 seconds. Latency averages delivered")
    print("packets only; loss counts packets explicitly dropped; throughput is delivered")
    print("payload bits divided by the 10-second simulation window.")


if __name__ == "__main__":
    main()
