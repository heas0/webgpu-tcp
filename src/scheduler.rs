use std::{
    collections::VecDeque,
    fmt,
    num::NonZeroUsize,
    str::FromStr,
    sync::mpsc::{Receiver, Sender, TryRecvError},
    time::{Duration, Instant},
};

use crate::{
    gpu::GpuExecutorState,
    task::{Priority, TaskRequest, TaskResponse},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    Fifo,
    Priority(Option<NonZeroUsize>),
}

impl FromStr for Policy {
    type Err = &'static str;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "fifo" => Ok(Self::Fifo),
            "unlimited" => Ok(Self::Priority(None)),
            _ => s
                .parse()
                .map(|k| Self::Priority(Some(k)))
                .map_err(|_| "expected fifo, unlimited or a positive K"),
        }
    }
}

impl fmt::Display for Policy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Fifo => write!(f, "fifo"),
            Self::Priority(None) => write!(f, "unlimited"),
            Self::Priority(Some(k)) => write!(f, "k{k}"),
        }
    }
}

pub struct SchedulerState<T> {
    policy: Policy,
    hp_queue: VecDeque<T>,
    lp_queue: VecDeque<T>,
    in_flight: usize,
    peak: usize,
}

impl<T> SchedulerState<T> {
    pub fn new(policy: Policy) -> Self {
        Self {
            policy,
            hp_queue: VecDeque::new(),
            lp_queue: VecDeque::new(),
            in_flight: 0,
            peak: 0,
        }
    }

    pub fn enqueue(&mut self, priority: Priority, item: T) {
        if self.policy != Policy::Fifo && priority == Priority::High {
            self.hp_queue.push_back(item);
        } else {
            self.lp_queue.push_back(item);
        }
    }

    fn has_slot(&self) -> bool {
        match self.policy {
            Policy::Priority(Some(k)) => self.in_flight < k.get(),
            _ => true,
        }
    }

    fn take_next(&mut self) -> Option<T> {
        if !self.has_slot() {
            return None;
        }
        self.hp_queue
            .pop_front()
            .or_else(|| self.lp_queue.pop_front())
    }

    fn submitted(&mut self) {
        assert!(self.has_slot());
        self.in_flight += 1;
        self.peak = self.peak.max(self.in_flight);
    }

    fn completed(&mut self, count: usize) {
        self.in_flight = self
            .in_flight
            .checked_sub(count)
            .expect("unmatched GPU completion");
    }

    fn empty(&self) -> bool {
        self.hp_queue.is_empty() && self.lp_queue.is_empty()
    }
}

pub(crate) struct Job {
    pub task: TaskRequest,
    pub enqueued: Instant,
    pub reply: Sender<TaskResponse>,
}

// One owner of the GPU. Network threads never block it on socket I/O.
// Draining the channel before each choice also considers arrivals during a poll.
pub(crate) fn run(
    gpu: &mut GpuExecutorState,
    policy: Policy,
    rx: Receiver<Job>,
) -> anyhow::Result<usize> {
    let mut state = SchedulerState::new(policy);
    let mut closed = false;
    loop {
        if state.in_flight == 0 && state.empty() {
            match rx.recv() {
                Ok(job) => state.enqueue(job.task.priority, job),
                Err(_) => break,
            }
        }
        while !closed {
            match rx.try_recv() {
                Ok(job) => state.enqueue(job.task.priority, job),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => closed = true,
            }
        }
        if let Some(job) = state.take_next() {
            let wait_us = job.enqueued.elapsed().as_micros() as u64;
            match gpu.submit(&job.task, job.reply.clone(), wait_us) {
                Ok(()) => state.submitted(),
                Err(e) => {
                    let _ = job.reply.send(TaskResponse::error(job.task.task_id, e));
                }
            }
            state.completed(gpu.poll(None)?);
        } else {
            // If a slot is available, wake up quickly for new arrivals. With a full
            // window a new job must wait for completion anyway.
            let timeout = if state.has_slot() && !closed {
                Duration::from_micros(200)
            } else {
                Duration::from_secs(1)
            };
            state.completed(gpu.poll(Some(timeout))?);
        }
    }
    Ok(state.peak)
}

#[cfg(test)]
mod tests {
    use super::*;
    use Priority::*;

    #[test]
    fn fifo_and_strict_priority_preserve_order_within_classes() {
        for (policy, expected) in [("fifo", [0, 1, 2, 3]), ("unlimited", [1, 3, 0, 2])] {
            let mut s = SchedulerState::new(policy.parse().unwrap());
            for (id, priority) in [Low, High, Low, High].into_iter().enumerate() {
                s.enqueue(priority, id);
            }
            for id in expected {
                assert_eq!(s.take_next(), Some(id));
                s.submitted();
            }
            assert_eq!(s.peak, 4);
        }
    }

    #[test]
    fn late_hp_takes_the_first_released_slot() {
        for k in [1, 2, 4] {
            let mut s = SchedulerState::new(Policy::Priority(NonZeroUsize::new(k)));
            for id in 0..k + 1 {
                s.enqueue(Low, id);
            }
            for id in 0..k {
                assert_eq!(s.take_next(), Some(id));
                s.submitted();
            }
            s.enqueue(High, 42);
            assert_eq!(s.take_next(), None);
            s.completed(1);
            assert_eq!(s.take_next(), Some(42));
            // An encoding failure does not consume the slot.
            assert_eq!(s.take_next(), Some(k));
            s.submitted();
            assert_eq!(s.peak, k);
            s.completed(k);
            assert_eq!(s.in_flight, 0);
        }
        assert!("0".parse::<Policy>().is_err());
    }
}
