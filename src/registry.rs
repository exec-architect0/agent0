//! Cordis-like service registry + event bus — the dsh plugin spine.
//!
//! dsh is built on the Cordis service framework: plugins register named
//! services, receive a `Disposer` that unregisters on drop, and communicate
//! through events with several dispatch flavours (emit / waterfall /
//! serial / parallel / bail). This module ports that seam to plain Rust.
//!
//! Divergence from dsh: dsh events are async (handlers return futures).
//! Here handlers are synchronous `Fn(Value) -> Result<Option<Value>, String>`
//! closures. Dispatch is therefore sequential even for `parallel`/`bail`
//! (they keep their "call all / first Some wins" result semantics, just
//! without concurrency). Calling a handler never holds the handler lock:
//! handlers are snapshotted first, so a handler may re-enter the bus
//! (register/unregister/emit) without deadlocking.

use serde_json::Value;
use std::any::Any;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, Weak};

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// A synchronous event handler: receives the payload, may return a
/// replacement/result value (`Some`), pass (`None`), or abort (`Err`).
pub type Handler = Arc<dyn Fn(Value) -> Result<Option<Value>, String> + Send + Sync>;

struct HandlerEntry {
    id: u64,
    handler: Handler,
}

struct ServiceEntry {
    id: u64,
    value: Arc<dyn Any + Send + Sync>,
}

/// Handle that removes a registration when dropped (or via `dispose`).
/// Returned by both `ServiceRegistry::register` and `EventBus::on`.
pub struct Disposer {
    inner: Option<DisposerInner>,
}

enum DisposerInner {
    Service {
        services: Weak<Mutex<HashMap<String, ServiceEntry>>>,
        name: String,
        id: u64,
    },
    Event {
        handlers: Weak<Mutex<HashMap<String, Vec<HandlerEntry>>>>,
        event: String,
        id: u64,
    },
}

impl Disposer {
    fn remove(&mut self) {
        let Some(inner) = self.inner.take() else {
            return;
        };
        match inner {
            DisposerInner::Service { services, name, id } => {
                if let Some(map) = services.upgrade() {
                    // Only remove if this disposer still owns the current
                    // registration (a re-register replaced it wholesale).
                    let mut map = lock(&map);
                    if map.get(&name).is_some_and(|e| e.id == id) {
                        map.remove(&name);
                    }
                }
            }
            DisposerInner::Event {
                handlers,
                event,
                id,
            } => {
                if let Some(map) = handlers.upgrade() {
                    let mut map = lock(&map);
                    if let Some(list) = map.get_mut(&event) {
                        list.retain(|e| e.id != id);
                        if list.is_empty() {
                            map.remove(&event);
                        }
                    }
                }
            }
        }
    }

    /// Remove the registration now (same as dropping).
    pub fn dispose(mut self) {
        self.remove();
    }
}

impl Drop for Disposer {
    fn drop(&mut self) {
        self.remove();
    }
}

// ---------------------------------------------------------------------------
// Event bus
// ---------------------------------------------------------------------------

/// Synchronous event bus with Cordis-style dispatch flavours.
pub struct EventBus {
    handlers: Arc<Mutex<HashMap<String, Vec<HandlerEntry>>>>,
    next_id: AtomicU64,
}

impl Default for EventBus {
    fn default() -> Self {
        Self::new()
    }
}

impl EventBus {
    pub fn new() -> Self {
        Self {
            handlers: Arc::new(Mutex::new(HashMap::new())),
            next_id: AtomicU64::new(1),
        }
    }

    /// Subscribe `h` to `event` (appended after existing handlers).
    /// The returned `Disposer` unsubscribes on drop.
    pub fn on(&self, event: &str, h: Handler) -> Disposer {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        lock(&self.handlers)
            .entry(event.to_string())
            .or_default()
            .push(HandlerEntry { id, handler: h });
        Disposer {
            inner: Some(DisposerInner::Event {
                handlers: Arc::downgrade(&self.handlers),
                event: event.to_string(),
                id,
            }),
        }
    }

    fn snapshot(&self, event: &str) -> Vec<Handler> {
        lock(&self.handlers)
            .get(event)
            .map(|list| list.iter().map(|e| Arc::clone(&e.handler)).collect())
            .unwrap_or_default()
    }

    /// Fire-and-forget: call every handler in registration order, ignoring
    /// results and errors.
    pub fn emit(&self, event: &str, payload: Value) {
        for h in self.snapshot(event) {
            let _ = h(payload.clone());
        }
    }

    /// Chain: each handler may replace the payload via `Some`; `Err`
    /// aborts the chain and propagates. Returns the final payload.
    pub fn waterfall(&self, event: &str, payload: Value) -> Result<Value, String> {
        let mut current = payload;
        for h in self.snapshot(event) {
            if let Some(next) = h(current.clone())? {
                current = next;
            }
        }
        Ok(current)
    }

    /// In registration order; the first handler returning `Some` stops the
    /// chain and that value is the result. No `Some` → `Ok(None)`.
    pub fn serial(&self, event: &str, payload: Value) -> Result<Option<Value>, String> {
        for h in self.snapshot(event) {
            if let Some(v) = h(payload.clone())? {
                return Ok(Some(v));
            }
        }
        Ok(None)
    }

    /// Call every handler (in registration order; synchronous), collecting
    /// the `Some` results in order. If any handler errors, all handlers
    /// are still called, then the first error is returned.
    pub fn parallel(&self, event: &str, payload: Value) -> Result<Vec<Value>, String> {
        let mut out: Vec<Value> = Vec::new();
        let mut first_err: Option<String> = None;
        for h in self.snapshot(event) {
            match h(payload.clone()) {
                Ok(Some(v)) => out.push(v),
                Ok(None) => {}
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(out),
        }
    }

    /// First `Some` wins (in registration order — the synchronous analogue
    /// of Cordis' parallel race). No `Some` → `Ok(None)`; `Err` aborts.
    pub fn bail(&self, event: &str, payload: Value) -> Result<Option<Value>, String> {
        for h in self.snapshot(event) {
            if let Some(v) = h(payload.clone())? {
                return Ok(Some(v));
            }
        }
        Ok(None)
    }
}

// ---------------------------------------------------------------------------
// Service registry
// ---------------------------------------------------------------------------

/// Named service store. Each registry owns one `EventBus` (`events()`).
pub struct ServiceRegistry {
    services: Arc<Mutex<HashMap<String, ServiceEntry>>>,
    events: Arc<EventBus>,
    next_id: AtomicU64,
}

impl Default for ServiceRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl ServiceRegistry {
    pub fn new() -> Self {
        Self {
            services: Arc::new(Mutex::new(HashMap::new())),
            events: Arc::new(EventBus::new()),
            next_id: AtomicU64::new(1),
        }
    }

    /// Register `value` under `name`, replacing any previous registration.
    /// The returned `Disposer` removes this registration on drop — but only
    /// if it is still the current one for `name`.
    pub fn register<T: Any + Send + Sync>(&self, name: &str, value: T) -> Disposer {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let entry = ServiceEntry {
            id,
            value: Arc::new(value),
        };
        lock(&self.services).insert(name.to_string(), entry);
        Disposer {
            inner: Some(DisposerInner::Service {
                services: Arc::downgrade(&self.services),
                name: name.to_string(),
                id,
            }),
        }
    }

    /// Look up a service by name, downcasting to `T`. `None` if absent or
    /// if the registered value is not a `T`.
    pub fn get<T: Any + Send + Sync>(&self, name: &str) -> Option<Arc<T>> {
        let value = {
            let guard = lock(&self.services);
            guard.get(name)?.value.clone()
        };
        value.downcast::<T>().ok()
    }

    pub fn has(&self, name: &str) -> bool {
        lock(&self.services).contains_key(name)
    }

    /// Registered names, sorted.
    pub fn names(&self) -> Vec<String> {
        let mut names: Vec<String> = lock(&self.services).keys().cloned().collect();
        names.sort();
        names
    }

    pub fn events(&self) -> Arc<EventBus> {
        Arc::clone(&self.events)
    }
}

// ---------------------------------------------------------------------------
// Effects (LIFO cleanup stack)
// ---------------------------------------------------------------------------

/// LIFO stack of cleanup closures — the Rust analogue of Cordis plugin
/// teardown lists. `unwind` (or drop) runs entries newest-first.
pub struct Effects {
    stack: Vec<Box<dyn FnOnce() + Send>>,
}

impl Default for Effects {
    fn default() -> Self {
        Self::new()
    }
}

impl Effects {
    pub fn new() -> Self {
        Self { stack: Vec::new() }
    }

    pub fn push(&mut self, effect: Box<dyn FnOnce() + Send>) {
        self.stack.push(effect);
    }

    fn run_all(&mut self) {
        while let Some(f) = self.stack.pop() {
            f();
        }
    }

    /// Run all pending effects, newest first.
    pub fn unwind(mut self) {
        self.run_all();
    }
}

impl Drop for Effects {
    fn drop(&mut self) {
        self.run_all();
    }
}

// ---------------------------------------------------------------------------
// Scope (child registry with parent fallback)
// ---------------------------------------------------------------------------

/// A named child scope over a `ServiceRegistry`. `get`/`has` consult the
/// scope's own registry first, then fall back to the parent. `register`
/// always writes to the own registry (shadowing the parent).
pub struct Scope {
    name: String,
    own: Arc<ServiceRegistry>,
    parent: Option<Arc<ServiceRegistry>>,
}

impl Scope {
    pub fn new(name: impl Into<String>, parent: Option<Arc<ServiceRegistry>>) -> Self {
        Self {
            name: name.into(),
            own: Arc::new(ServiceRegistry::new()),
            parent,
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// This scope's own registry (registrations never leak to the parent).
    pub fn registry(&self) -> Arc<ServiceRegistry> {
        Arc::clone(&self.own)
    }

    pub fn register<T: Any + Send + Sync>(&self, name: &str, value: T) -> Disposer {
        self.own.register(name, value)
    }

    pub fn get<T: Any + Send + Sync>(&self, name: &str) -> Option<Arc<T>> {
        if let Some(v) = self.own.get::<T>(name) {
            return Some(v);
        }
        self.parent.as_ref().and_then(|p| p.get::<T>(name))
    }

    pub fn has(&self, name: &str) -> bool {
        self.own.has(name) || self.parent.as_ref().is_some_and(|p| p.has(name))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

    fn log() -> Arc<Mutex<Vec<i32>>> {
        Arc::new(Mutex::new(Vec::new()))
    }

    fn handler<F>(f: F) -> Handler
    where
        F: Fn(Value) -> Result<Option<Value>, String> + Send + Sync + 'static,
    {
        Arc::new(f)
    }

    #[test]
    fn register_get_dispose() {
        let reg = ServiceRegistry::new();
        let d = reg.register("greeting", "hello".to_string());
        assert!(reg.has("greeting"));
        assert_eq!(reg.names(), vec!["greeting".to_string()]);
        assert_eq!(*reg.get::<String>("greeting").unwrap(), "hello");
        // Wrong type → None, presence unaffected.
        assert!(reg.get::<u32>("greeting").is_none());
        assert!(reg.has("greeting"));
        d.dispose();
        assert!(!reg.has("greeting"));
        assert!(reg.get::<String>("greeting").is_none());
    }

    #[test]
    fn drop_disposes_and_stale_disposer_does_not_remove_replacement() {
        let reg = ServiceRegistry::new();
        let old = reg.register("svc", 1_u32);
        let _new = reg.register("svc", 2_u32);
        drop(old); // stale: must not remove the replacement
        assert_eq!(*reg.get::<u32>("svc").unwrap(), 2);
        let d = reg.register("dropme", 3_u32);
        drop(d); // Drop removes
        assert!(!reg.has("dropme"));
    }

    #[test]
    fn effects_unwind_lifo_and_drop_unwinds() {
        let order = log();
        let mut fx = Effects::new();
        for n in [1, 2, 3] {
            let order = Arc::clone(&order);
            fx.push(Box::new(move || lock(&order).push(n)));
        }
        fx.unwind();
        assert_eq!(*lock(&order), vec![3, 2, 1]);

        let order2 = log();
        {
            let mut fx = Effects::new();
            for n in [7, 8] {
                let order2c = Arc::clone(&order2);
                fx.push(Box::new(move || lock(&order2c).push(n)));
            }
        } // drop unwinds
        assert_eq!(*lock(&order2), vec![8, 7]);
    }

    #[test]
    fn waterfall_chains_transforms_and_aborts_on_err() {
        let bus = EventBus::new();
        let _d1 = bus.on(
            "math",
            handler(|v| Ok(Some(json!(v.as_i64().unwrap_or(0) + 1)))),
        );
        let _d2 = bus.on(
            "math",
            handler(|v| Ok(Some(json!(v.as_i64().unwrap_or(0) * 2)))),
        );
        let _d3 = bus.on("math", handler(|_v| Ok(None)));
        assert_eq!(bus.waterfall("math", json!(1)).unwrap(), json!(4));

        let called_after_err = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&called_after_err);
        let _d4 = bus.on("boom", handler(|_v| Err("kaboom".to_string())));
        let _d5 = bus.on(
            "boom",
            handler(move |_v| {
                flag.store(true, AtomicOrdering::SeqCst);
                Ok(None)
            }),
        );
        let err = bus.waterfall("boom", json!(0)).unwrap_err();
        assert!(err.contains("kaboom"), "err: {err}");
        assert!(!called_after_err.load(AtomicOrdering::SeqCst));
    }

    #[test]
    fn serial_stops_at_first_some() {
        let bus = EventBus::new();
        let seen = log();
        let seen1 = Arc::clone(&seen);
        let _d1 = bus.on(
            "e",
            handler(move |_v| {
                lock(&seen1).push(1);
                Ok(None)
            }),
        );
        let _d2 = bus.on("e", handler(|_v| Ok(Some(json!("stop")))));
        let seen3 = Arc::clone(&seen);
        let _d3 = bus.on(
            "e",
            handler(move |_v| {
                lock(&seen3).push(3);
                Ok(Some(json!("late")))
            }),
        );
        assert_eq!(bus.serial("e", json!(null)).unwrap(), Some(json!("stop")));
        assert_eq!(*lock(&seen), vec![1]); // third handler never ran
        assert_eq!(bus.serial("nope", json!(null)).unwrap(), None);
    }

    #[test]
    fn parallel_collects_all_somes_and_calls_every_handler() {
        let bus = EventBus::new();
        let seen = log();
        let mut keep: Vec<Disposer> = Vec::new();
        for n in [1_i32, 2, 3] {
            let seen_c = Arc::clone(&seen);
            keep.push(bus.on(
                "e",
                handler(move |_v| {
                    lock(&seen_c).push(n);
                    if n == 2 {
                        Ok(None)
                    } else {
                        Ok(Some(json!(n)))
                    }
                }),
            ));
        }
        assert_eq!(keep.len(), 3);
        let out = bus.parallel("e", json!(null)).unwrap();
        assert_eq!(out, vec![json!(1), json!(3)]);
        assert_eq!(*lock(&seen), vec![1, 2, 3]);
    }

    #[test]
    fn bail_first_some_wins_and_emit_ignores_errors() {
        let bus = EventBus::new();
        let mut keep: Vec<Disposer> = Vec::new();
        keep.push(bus.on("e", handler(|_v| Ok(None))));
        keep.push(bus.on("e", handler(|_v| Ok(Some(json!("win"))))));
        keep.push(bus.on("e", handler(|_v| Ok(Some(json!("lose"))))));
        assert_eq!(bus.bail("e", json!(null)).unwrap(), Some(json!("win")));

        let seen = log();
        let seen_c = Arc::clone(&seen);
        keep.push(bus.on(
            "f",
            handler(move |_v| {
                lock(&seen_c).push(1);
                Err("ignored".to_string())
            }),
        ));
        let seen_c = Arc::clone(&seen);
        keep.push(bus.on(
            "f",
            handler(move |_v| {
                lock(&seen_c).push(2);
                Ok(Some(json!(0)))
            }),
        ));
        bus.emit("f", json!(null)); // must not panic, must call both
        assert_eq!(*lock(&seen), vec![1, 2]);
    }

    #[test]
    fn event_disposer_unsubscribes() {
        let bus = EventBus::new();
        let seen = log();
        let seen_c = Arc::clone(&seen);
        let d = bus.on(
            "e",
            handler(move |_v| {
                lock(&seen_c).push(1);
                Ok(None)
            }),
        );
        bus.emit("e", json!(null));
        d.dispose();
        bus.emit("e", json!(null));
        assert_eq!(*lock(&seen), vec![1]);
    }

    #[test]
    fn scope_falls_back_to_parent_and_shadows() {
        let parent = Arc::new(ServiceRegistry::new());
        let _pd = parent.register("svc", "parent".to_string());
        let scope = Scope::new("child", Some(Arc::clone(&parent)));
        assert_eq!(scope.name(), "child");
        assert!(scope.has("svc"));
        assert_eq!(*scope.get::<String>("svc").unwrap(), "parent");

        let d = scope.register("svc", "child".to_string());
        assert_eq!(*scope.get::<String>("svc").unwrap(), "child");
        assert_eq!(*parent.get::<String>("svc").unwrap(), "parent");
        drop(d);
        assert_eq!(*scope.get::<String>("svc").unwrap(), "parent");
        assert!(scope.get::<String>("missing").is_none());
        assert!(!scope.has("missing"));
    }

    #[test]
    fn registry_events_accessor_is_shared() {
        let reg = ServiceRegistry::new();
        let _d = reg.events().on("e", handler(|_v| Ok(None)));
        // Same bus instance backs the registry accessor.
        assert!(Arc::ptr_eq(&reg.events(), &reg.events()));
    }
}
