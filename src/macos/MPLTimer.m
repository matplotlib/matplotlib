#import "MPLTimer.h"
#import "MPLUtils.h"


@implementation MPLTimer {
    dispatch_source_t _source;
    uint64_t _intervalInNsecs;
}


#pragma mark - Lifecycle

- (instancetype) init
{
    if ((self = [super init])) {
        MPLLog("[Lifecycle] MPLTimer<%p> init", self);
    }

    return self;
}


- (void) dealloc
{
    MPLLog("[Lifecycle] MPLTimer<%p> dealloc", self);
}


#pragma mark - Private Methods

- (void) _handleSourceCancel:(dispatch_source_t)source
{
    if (source != _source) return;
    _source = nil;
}


- (void) _handleSourceEvent:(dispatch_source_t)source
{
    if (source != _source) return;

    MPLLog("[Timer] MPLTimer<%p> - _handleSourceEvent proceeding", self);

    if ([self isSingleShot]) {
        [self _cancelAndClearSource];
    }

    MPLCallMethod(_pyObject, "_on_timer", "");
}


- (void) _cancelAndClearSource
{
    MPLLog("[Timer] MPLTimer<%p> - _cancelAndClearSource", self);

    dispatch_source_t source = _source;
    _source = nil;
    if (source) dispatch_source_cancel(source);
}


- (void) _restartTimer
{
    MPLLog("[Timer] MPLTimer<%p> _restartTimer called, _source is %p", self, _source);

    dispatch_source_t source = dispatch_source_create(
        DISPATCH_SOURCE_TYPE_TIMER, 0, 0, dispatch_get_main_queue()
    );

    dispatch_time_t start = dispatch_time(DISPATCH_TIME_NOW, _intervalInNsecs);
    dispatch_source_set_timer(source, start, _intervalInNsecs, 0);

    __weak MPLTimer *weakSelf = self;
    __weak dispatch_source_t weakSource = source;
    dispatch_source_set_event_handler( source, ^{ [weakSelf _handleSourceEvent:weakSource];  });
    dispatch_source_set_cancel_handler(source, ^{ [weakSelf _handleSourceCancel:weakSource]; });

    [self _cancelAndClearSource];
    _source = source;
    dispatch_activate(source);

    MPLLog("[Timer] MPLTimer<%p> _restartTimer finished, _source is now %p", self, _source);
}


#pragma mark - Public Methods

- (void) start
{
    MPLLog("[Timer] MPLTimer<%p> - start", self);
    [self _restartTimer];
}


- (void) stop
{
    MPLLog("[Timer] MPLTimer<%p> - stop", self);
    [self _cancelAndClearSource];
}


- (void) updateIntervalInMsecs:(int)intervalInMsecs
{
    MPLLog("[Timer] MPLTimer<%p> - updateIntervalInMsecs: %ld", self, (long)intervalInMsecs);
    _intervalInNsecs = intervalInMsecs * NSEC_PER_MSEC;
    if (_source) [self _restartTimer];
}


@end
