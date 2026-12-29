#import <AppKit/AppKit.h>
#import "MPLUtils.h"

NS_ASSUME_NONNULL_BEGIN

typedef NS_ENUM(NSInteger, MPLAppIconAppearance) {
    MPLAppIconAppearanceSystem,
    MPLAppIconAppearanceLight,
    MPLAppIconAppearanceDark
};

@interface MPLAppDelegate : NSObject <NSApplicationDelegate>

- (instancetype) initWithImageDictionary: (MPLStringDictionary *) imageDictionary
                       appIconAppearance: (MPLAppIconAppearance) appIconAppearance;

@property (nonatomic, readonly) MPLStringDictionary *imageDictionary;
@property (nonatomic, readonly) MPLAppIconAppearance appIconAppearance;

@end

NS_ASSUME_NONNULL_END
